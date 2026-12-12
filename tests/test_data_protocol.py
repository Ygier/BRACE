import importlib.util
from pathlib import Path

import pandas as pd

from agentic_cf_ctr.datasets.ml100k.preprocess import preprocess_interactions
from agentic_cf_ctr.datasets.ml100k.sample_builder import build_samples
from agentic_cf_ctr.datasets.ml100k.splitter import temporal_split, temporal_split_train_userwise


def test_official_format_adapter_and_temporal_history_protocol(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/import_ml100k.py"
    spec = importlib.util.spec_from_file_location("import_ml100k", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "u.user").write_text("1|25|F|student|00000\n")
    (raw / "u.genre").write_text("unknown|0\nDrama|1\n")
    (raw / "u.item").write_text("1|Film (1995)|01-Jan-1995||url|0|1\n")
    (raw / "u.data").write_text("".join(f"1\t1\t{rating}\t{i}\n" for i, rating in enumerate([1,4,2,5,1,4,2,5,1,4,3], 1)))
    out = tmp_path / "normalized"
    module.import_ml100k(raw, out)
    users, items, ratings = [pd.read_csv(out / f"{name}.csv") for name in ["users", "items", "interactions"]]
    assert items.candidate_year.tolist() == [1995]
    interactions = preprocess_interactions(ratings)
    assert len(interactions) == 10 and set(interactions.label) == {0, 1}
    samples = build_samples(interactions, users, items)
    assert all(all(t < row.timestamp for t in row.user_history_timestamps) for row in samples.itertuples())
    train, val, test = temporal_split(samples)
    assert [len(train), len(val), len(test)] == [8, 1, 1]
    base, calib = temporal_split_train_userwise(train, calib_ratio=.15, min_user_train_samples=2)
    assert set(base.sample_id).isdisjoint(calib.sample_id)
    assert base.timestamp.max() < calib.timestamp.min() < val.timestamp.min() < test.timestamp.min()
