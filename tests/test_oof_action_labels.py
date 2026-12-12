import numpy as np
import pandas as pd

from agentic_cf_ctr.routing.oof_action_labels import ACTIONS, build_oof_action_labels


def test_oof_action_labels_are_calib_train_only_and_complete():
    frame = pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(12)],
            "label": [0, 1] * 6,
            "base_score": np.linspace(0.2, 0.8, 12),
            "base_logit": np.linspace(-1.0, 1.0, 12),
            "base_uncertainty": np.linspace(0.1, 0.4, 12),
            "agent_used": [True] * 12,
            "agent_valid": [True] * 12,
            "agent_click_tendency": ["support", "conflict", "neutral"] * 4,
            "short_confidence": np.linspace(0.1, 0.9, 12),
            "long_confidence": np.linspace(0.2, 0.8, 12),
            "collab_confidence": np.linspace(0.3, 0.7, 12),
            "conflict_score": np.linspace(0.0, 0.5, 12),
            "path_count": [1, 2, 1, 3] * 3,
            "support_path_count": [1, 1, 0, 2] * 3,
            "conflict_path_count": [0, 1, 1, 1] * 3,
            "path_conflict": [0, 1, 1, 0] * 3,
            "support_strength": np.linspace(0.1, 0.9, 12),
            "conflict_strength": np.linspace(0.0, 0.6, 12),
            "conflict_strength_ratio": np.linspace(0.0, 1.0, 12),
            "net_path_strength": np.linspace(-0.5, 0.5, 12),
            "user_sparsity": np.linspace(0.0, 0.3, 12),
            "item_tailness": np.linspace(0.1, 0.4, 12),
        }
    )

    table = build_oof_action_labels(
        frame,
        action_feature_columns={
            "light_agent": ["base_score", "base_logit", "base_uncertainty", "short_confidence", "long_confidence"],
            "full_agent": [
                "base_score",
                "base_logit",
                "base_uncertainty",
                "short_confidence",
                "long_confidence",
                "collab_confidence",
                "conflict_score",
                "path_count",
                "support_path_count",
                "conflict_path_count",
                "path_conflict",
                "support_strength",
                "conflict_strength",
                "conflict_strength_ratio",
                "net_path_strength",
                "user_sparsity",
                "item_tailness",
            ],
        },
        config={"n_splits": 3, "random_seed": 7},
    )

    assert len(table) == len(frame)
    assert table["score_light"].notna().all()
    assert table["score_full"].notna().all()
    assert set(table["route_action_label"]).issubset(set(ACTIONS))
    assert set(table["oof_fold"]) == {0, 1, 2}
