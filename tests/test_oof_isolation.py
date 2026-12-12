import numpy as np
import pandas as pd

from agentic_cf_ctr.routing import oof_action_labels as oof


def test_heldout_rows_never_participate_in_their_own_calibrator_fit(monkeypatch):
    heldouts = []
    class TrackingModel:
        def fit(self, X, y):
            self.fit_ids = set(X.index)
        def predict_proba(self, X):
            assert self.fit_ids.isdisjoint(X.index)
            heldouts.extend(X.index)
            return np.tile([.4, .6], (len(X), 1))
    monkeypatch.setattr(oof, "_make_model", lambda y, max_iter: TrackingModel())
    frame = pd.DataFrame({"sample_id": [f"s{i}" for i in range(12)],
                          "label": [0, 1] * 6, "base_score": [.5] * 12, "x": range(12)})
    result = oof.build_oof_action_labels(frame,
        action_feature_columns={"light_agent": ["x"], "full_agent": ["x"]}, config={"n_splits": 3})
    assert len(heldouts) == 24  # One held-out prediction per action per sample.
    assert all(heldouts.count(i) == 2 for i in range(12))
    assert result.oof_fold.ge(0).all()
