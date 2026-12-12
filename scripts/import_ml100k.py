"""Normalize an official, locally downloaded MovieLens-100K directory."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import pandas as pd


def import_ml100k(raw: Path, output: Path) -> None:
    files = [output / f"{name}.csv" for name in ["users", "items", "interactions"]]
    if any(path.exists() for path in files):
        raise FileExistsError("Choose an empty output directory; normalized data already exists.")
    users = pd.read_csv(raw / "u.user", sep="|", header=None,
                        names=["user_id", "age", "gender", "occupation", "zip_code"], encoding="latin-1")
    genre_table = pd.read_csv(raw / "u.genre", sep="|", header=None, names=["genre", "id"], encoding="latin-1")
    genre_names = genre_table.genre.tolist()
    movies = pd.read_csv(raw / "u.item", sep="|", header=None, encoding="latin-1")
    if movies.shape[1] != 5 + len(genre_names):
        raise ValueError("Expected official ML-100K u.item genre columns.")
    titles = movies[1].fillna("").astype(str)
    items = pd.DataFrame({
        "item_id": movies[0],
        "candidate_title": titles.map(lambda x: re.sub(r"\s*\(\d{4}\)\s*$", "", x)),
        "candidate_year": titles.str.extract(r"\((\d{4})\)\s*$", expand=False).fillna("0").astype(int),
        "candidate_genres": movies.iloc[:, 5:].apply(
            lambda row: "|".join(name for name, flag in zip(genre_names, row) if flag == 1), axis=1),
    })
    ratings = pd.read_csv(raw / "u.data", sep="\t", header=None,
                          names=["user_id", "item_id", "rating", "timestamp"])
    output.mkdir(parents=True, exist_ok=True)
    for frame, path in zip([users, items, ratings], files):
        frame.to_csv(path, index=False)
    print(f"Imported {len(ratings)} ratings into {output}. Rating filtering occurs in prepare_data.py.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/ml100k"))
    args = parser.parse_args()
    import_ml100k(args.raw_dir, args.output_dir)
