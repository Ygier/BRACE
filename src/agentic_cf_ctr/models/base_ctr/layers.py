"""Reusable layers for custom PyTorch CTR models."""

from __future__ import annotations

import torch
from torch import nn


class EmbeddingLayer(nn.Module):
    """Container for sparse feature embedding tables."""

    def __init__(self, feature_cardinalities: dict[str, int], embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embeddings = nn.ModuleDict(
            {
                feature_name: nn.Embedding(cardinality, embedding_dim, padding_idx=0)
                for feature_name, cardinality in feature_cardinalities.items()
            }
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for embedding in self.embeddings.values():
            nn.init.normal_(embedding.weight, mean=0.0, std=0.01)
            if embedding.padding_idx is not None:
                with torch.no_grad():
                    embedding.weight[embedding.padding_idx].fill_(0.0)

    def forward(self, batch: dict[str, torch.Tensor], feature_names: list[str]) -> list[torch.Tensor]:
        return [self.embeddings[name](batch[name]) for name in feature_names]

    def embed(self, feature_name: str, values: torch.Tensor) -> torch.Tensor:
        return self.embeddings[feature_name](values)


class MLP(nn.Module):
    """Simple feed-forward network used by the DNN part of DeepFM."""

    def __init__(
        self,
        input_dim: int,
        hidden_units: list[int],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_units:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        self.network = nn.Sequential(*layers)
        self.output_dim = current_dim

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class FactorizationMachine(nn.Module):
    """Second-order factorization machine interaction layer."""

    def forward(self, field_embeddings: torch.Tensor) -> torch.Tensor:
        square_of_sum = torch.sum(field_embeddings, dim=1) ** 2
        sum_of_square = torch.sum(field_embeddings**2, dim=1)
        interactions = 0.5 * torch.sum(square_of_sum - sum_of_square, dim=1)
        return interactions
