import pandas as pd

from agentic_cf_ctr.cf_graph.path_extractor import extract_paths_for_sample
from agentic_cf_ctr.cf_graph.path_scorer import score_item_path


def test_signed_item_path_scores_use_history_feedback():
    similarity = {"h1": {"c1": 0.8}}

    assert score_item_path("h1", "c1", similarity, 1) == 0.8
    assert score_item_path("h1", "c1", similarity, 0) == -0.8


def test_positive_history_similarity_support_and_negative_similarity_conflict():
    graph = {"user_item_label": {("u1", "liked"): 1, ("u1", "disliked"): 0}, "user_positive_items": {}}
    item_similarity = {"liked": {"candidate": 0.7}, "disliked": {"candidate": 0.6}}
    user_similarity = {}
    sample = pd.Series(
        {
            "sample_id": "s1",
            "user_id": "u1",
            "candidate_item_id": "candidate",
            "user_history_item_ids": ["liked", "disliked"],
            "user_history_labels": [1, 0],
        }
    )

    record = extract_paths_for_sample(sample, graph, item_similarity, user_similarity, top_m_support=5, top_k_conflict=5)
    paths = {path["nodes"][1]: path for path in record["paths"]}

    assert paths["liked"]["support_type"] == "support"
    assert paths["liked"]["path_score"] > 0
    assert paths["disliked"]["support_type"] == "conflict"
    assert paths["disliked"]["path_score"] < 0


def test_path_uses_train_edges_and_product_of_the_edges_it_displays():
    graph = {"user_item_label": {("v", "bridge"): 0},
             "user_positive_items": {}, "user_negative_items": {"v": {"bridge"}}}
    sample = {"sample_id": "s", "user_id": "u", "candidate_item_id": "c",
              "user_history_item_ids": ["heldout"], "user_history_labels": [1]}
    result = extract_paths_for_sample(sample, graph,
        {"bridge": {"c": .5}, "heldout": {"c": .9}}, {"u": {"v": .8}})
    assert len(result["paths"]) == 1  # Held-out history cannot create a graph interaction edge.
    path = result["paths"][0]
    assert path["nodes"] == ["u", "v", "bridge", "c"]
    assert path["path_score"] == -.4  # user similarity × feedback sign × item similarity
