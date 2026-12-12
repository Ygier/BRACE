# Structured evidence contracts

The executable prompt templates live in
[`agents/prompt_builder.py`](../src/agentic_cf_ctr/agents/prompt_builder.py).
Keeping one source of truth prevents documentation templates from diverging from
the prompts used in calibration and inference.

| Module | Context | Structured output |
|:--|:--|:--|
| Short-term preference | Recent observed behavior + candidate metadata | Match score, support direction, confidence, reason |
| Long-term preference | Historical genre preferences + candidate metadata | Match score, alignment, risk, confidence, reason |
| Collaborative evidence | Train-only signed paths + path statistics | Collaborative support, reliability, conflict, confidence, reason |
| Routing agent | Pre-action base/hidden/path signals + history + metadata | One canonical `route_action` |

Evidence scores use a 1–5 scale and confidence uses [0, 1]. The deterministic
synthesis operator normalizes evidence fields; the selected calibrator estimates
CTR. The current target feedback, OOF utilities and downstream agent evidence do
not enter routing prompts. Executable schema and fallback checks are in
`agents/output_parser.py` and `routing/llm_router_parser.py`.
