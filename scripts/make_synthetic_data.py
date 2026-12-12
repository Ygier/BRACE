"""Create disposable, seeded interface-test data; no dataset is distributed."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def generate(output: Path, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=False)
    users = pd.DataFrame({"user_id": [f"user_{i}" for i in range(6)],
                          "gender": "unknown", "age": 0, "occupation": "unknown"})
    items = pd.DataFrame({"item_id": [f"item_{i}" for i in range(12)],
                          "candidate_title": [f"synthetic_item_{i}" for i in range(12)],
                          "candidate_genres": [f"group_{i % 3}" for i in range(12)],
                          "candidate_year": 0})
    rows = []
    for timestamp in range(120):
        user, item = timestamp % 6, int(rng.integers(12))
        positive = bool(rng.random() < (.7 if user % 3 == item % 3 else .3))
        rows.append({"user_id": f"user_{user}", "item_id": f"item_{item}",
                     "rating": 5 if positive else 1, "timestamp": timestamp})
    for name, frame in [("users", users), ("items", items), ("interactions", pd.DataFrame(rows))]:
        frame.to_csv(output / f"{name}.csv", index=False)
    print(f"Generated disposable synthetic data: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    generate(args.output_dir, args.seed)
