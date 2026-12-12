"""Retrieve explicit signed paths from train_base graph edges (paper Eqs. 4–7)."""
from typing import Any
import pandas as pd
from agentic_cf_ctr.cf_graph.path_features import build_path_features
from agentic_cf_ctr.cf_graph.path_scorer import score_item_path, score_user_path, score_multi_hop_path, support_type_from_score
from agentic_cf_ctr.cf_graph.path_types import ITEM_PATH, USER_PATH, MULTI_HOP_PATH
from agentic_cf_ctr.models.base_ctr.dataset import _to_list


def extract_paths_for_sample(sample, graph, item_similarity, user_similarity, top_m_support=5, top_k_conflict=5):
    row = sample if isinstance(sample, dict) else sample.to_dict()
    uid, candidate = row["user_id"], row["candidate_item_id"]
    edges = graph.get("user_item_label", {})
    paths = []
    def append(kind, nodes, score, description):
        if score:
            paths.append({"path_type": kind, "nodes": [str(n) for n in nodes], "path_score": float(score),
                          "support_type": support_type_from_score(score), "description": description})
    for history in _to_list(row.get("user_history_item_ids")):
        # Every interaction edge used in path evidence must exist in train_base.
        if (uid, history) not in edges or history == candidate:
            continue
        score = score_item_path(history, candidate, item_similarity, edges[(uid, history)])
        append(ITEM_PATH, [uid, history, candidate], score,
               f"User {uid} {'liked' if edges[(uid, history)] else 'disliked'} item {history}; item similarity links it to {candidate}.")
    for neighbor in user_similarity.get(uid, {}):
        score = score_user_path(uid, neighbor, candidate, user_similarity, edges)
        append(USER_PATH, [uid, neighbor, candidate], score,
               f"Similar user {neighbor} has observed feedback on candidate {candidate}.")
        known = set(graph.get("user_positive_items", {}).get(neighbor, set())) | set(graph.get("user_negative_items", {}).get(neighbor, set()))
        # U --user-sim--> U' --observed feedback--> I' --item-sim--> I.
        for bridge in sorted(known, key=str):
            if bridge == candidate:
                continue
            score = score_multi_hop_path(uid, bridge, neighbor, candidate, user_similarity, item_similarity, edges)
            append(MULTI_HOP_PATH, [uid, neighbor, bridge, candidate], score,
                   f"User {uid} is similar to {neighbor}; that user {'liked' if edges.get((neighbor, bridge)) else 'disliked'} item {bridge}, similar to {candidate}.")
    selected = []
    for kind, limit in [("support", top_m_support), ("conflict", top_k_conflict)]:
        candidates = [p for p in paths if p["support_type"] == kind]
        selected.extend(sorted(candidates, key=lambda p: (-abs(p["path_score"]), p["nodes"]))[:limit])
    return {"sample_id": row["sample_id"], "paths": selected, "path_features": build_path_features(selected)}


def extract_paths_for_samples(samples_df, graph, item_similarity, user_similarity, top_m_support=5, top_k_conflict=5, show_progress=True, progress_desc="Extract paths"):
    return [extract_paths_for_sample(row, graph, item_similarity, user_similarity, top_m_support, top_k_conflict)
            for _, row in samples_df.iterrows()]
