from agentic_cf_ctr.agents.output_parser import (
    parse_collaborative_output,
    parse_long_term_output,
    parse_short_term_output,
)
from agentic_cf_ctr.routing.llm_router_parser import parse_router_output


def test_prompt_json_examples_match_parsers():
    short_term = parse_short_term_output(
        '{"short_term_match":4,"support":"support","confidence":0.7,"reason":"recent positives align"}'
    )
    assert short_term["short_term_match"] == 4
    assert short_term["support"] == "support"

    long_term = parse_long_term_output(
        '{"long_term_match":3,"preference_alignment":"medium","risk":"medium","confidence":0.5,"reason":"mixed history"}'
    )
    assert long_term["long_term_match"] == 3
    assert long_term["preference_alignment"] == "medium"

    collaborative = parse_collaborative_output(
        '{"collaborative_support":2,"path_reliability":4,"path_conflict":4,"confidence":0.8,"reason":"conflict paths dominate"}'
    )
    assert collaborative["collaborative_support"] == 2
    assert collaborative["path_conflict"] == 4

    router = parse_router_output('{"route_action":"full_agent"}')
    assert router["route_action"] == "full_agent"
    assert router["parse_success"] is True
