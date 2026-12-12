from agentic_cf_ctr.agents.output_parser import parse_ces_output


def test_agent_json_parser_accepts_structured_evidence():
    parsed = parse_ces_output(
        '{"agent_click_tendency": 0.7, "short_term_match": 4, '
        '"long_term_match": 4, "collaborative_support": 3, '
        '"conflict_level": 2, "confidence": 0.6, '
        '"decision": "increase_base_score", "reason": "demo"}'
    )

    assert parsed["decision"] == "increase_base_score"
    assert parsed["short_term_match"] == 4
    assert parsed["agent_click_tendency"] == 0.7
