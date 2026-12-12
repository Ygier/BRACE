"""Lightweight custom PyTorch DeepFM model."""

from __future__ import annotations

import torch
from torch import nn

from agentic_cf_ctr.models.base_ctr.layers import EmbeddingLayer, FactorizationMachine, MLP


SPARSE_FEATURES = ["user_id", "candidate_item_id", "gender", "age", "occupation"]
MULTI_VALUE_FEATURES = ["candidate_genres", "user_history_item_ids"]


class DeepFM(nn.Module):
    """DeepFM model for sample-level CTR prediction."""

    def __init__(
        self,
        feature_cardinalities: dict[str, int],
        embedding_dim: int = 16,
        hidden_units: list[int] | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        hidden_units = hidden_units or [64, 32]
        self.field_names = SPARSE_FEATURES + MULTI_VALUE_FEATURES
        self.embedding_layer = EmbeddingLayer(feature_cardinalities, embedding_dim)
        self.linear_layer = EmbeddingLayer(feature_cardinalities, 1)
        self.fm = FactorizationMachine()
        self.dnn = MLP(len(self.field_names) * embedding_dim, hidden_units, dropout)
        self.dnn_output = nn.Linear(self.dnn.output_dim, 1)
        self.bias = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _masked_average(embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.float()
        denominator = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (embeddings * weights.unsqueeze(-1)).sum(dim=1) / denominator

    @staticmethod
    def _history_pool(
        embeddings: torch.Tensor,
        mask: torch.Tensor,
        history_labels: torch.Tensor,
    ) -> torch.Tensor:
        label_weights = history_labels.float().clamp_min(0.0) * mask.float()
        weighted_denominator = label_weights.sum(dim=1, keepdim=True)
        weighted_pool = (embeddings * label_weights.unsqueeze(-1)).sum(dim=1) / weighted_denominator.clamp_min(1.0)

        average_weights = mask.float()
        average_denominator = average_weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        average_pool = (embeddings * average_weights.unsqueeze(-1)).sum(dim=1) / average_denominator

        use_weighted = (weighted_denominator > 0).float()
        return weighted_pool * use_weighted + average_pool * (1.0 - use_weighted)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        sparse_embeddings = self.embedding_layer(batch, SPARSE_FEATURES)
        sparse_linear_terms = self.linear_layer(batch, SPARSE_FEATURES)

        genre_embeddings = self.embedding_layer.embed("candidate_genres", batch["candidate_genres"])
        pooled_genres = self._masked_average(genre_embeddings, batch["candidate_genres_mask"])
        genre_linear = self.linear_layer.embed("candidate_genres", batch["candidate_genres"])
        pooled_genre_linear = self._masked_average(genre_linear, batch["candidate_genres_mask"])

        history_embeddings = self.embedding_layer.embed(
            "user_history_item_ids",
            batch["user_history_item_ids"],
        )
        pooled_history = self._history_pool(
            history_embeddings,
            batch["user_history_mask"],
            batch["user_history_labels"],
        )
        history_linear = self.linear_layer.embed(
            "user_history_item_ids",
            batch["user_history_item_ids"],
        )
        pooled_history_linear = self._history_pool(
            history_linear,
            batch["user_history_mask"],
            batch["user_history_labels"],
        )

        field_embeddings = torch.stack(sparse_embeddings + [pooled_genres, pooled_history], dim=1)
        linear_terms = torch.stack(
            sparse_linear_terms + [pooled_genre_linear, pooled_history_linear],
            dim=1,
        )
        linear_logit = linear_terms.sum(dim=1).squeeze(-1)
        fm_logit = self.fm(field_embeddings)
        dnn_input = field_embeddings.flatten(start_dim=1)
        hidden = self.dnn(dnn_input)
        dnn_logit = self.dnn_output(hidden).squeeze(-1)
        logit = linear_logit + fm_logit + dnn_logit + self.bias
        score = torch.sigmoid(logit)
        return {"logit": logit, "score": score, "hidden": hidden}
