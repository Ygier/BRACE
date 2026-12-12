# BRACE Method and Implementation

BRACE combines train-only collaborative evidence, cross-fitted benefit supervision
and conditional agentic inference. The table below connects the method equations
to their executable components and verification checks.

| Method component | Implementation | Verification |
|:--|:--|:--|
| Base prediction, entropy and representation, Eqs. 1–3, 10 | DeepFM exports score, logit and DNN hidden vector; calibrators accept 32 hidden coordinates | Shared feature contract tests |
| Train-only graph and Jaccard links, Eqs. 4–5 | Graph is constructed from `train_base` feedback only; similarities use positive neighborhoods | Path extraction excludes interactions absent from the graph |
| Signed strength, Eq. 6 | Product of the actual similarity links and feedback signs listed by each path | Exact path-product test |
| Path aggregation, Eq. 7 | Support/conflict counts, strengths, ratio and textual summaries | Signed path and feature checks |
| Light evidence, Eq. 8 | Short- and long-term preference prompts contain no collaborative-path payload | Two-call and prompt-isolation tests |
| Full evidence, Eq. 9 | The same preference agents plus a collaborative agent; deterministic evidence synthesis | Three-call and shared-preference tests |
| Calibrated CTR, Eqs. 10–12 | Separate Light/Full calibrators trained on their own evidence; one shared label-free feature transformation | Training and inference use the same feature columns |
| OOF empirical benefits, Eqs. 13–14 | Fit on K−1 calibration folds and score held-out rows; default utility is BCE reduction | Held-out fitting isolation and full coverage tests |
| Routing SFT, Eq. 15 | Pre-action inputs only; assistant action tokens are supervised; action tokens survive truncation | Prompt exclusion and SFT masking tests |
| Conditional inference, Eq. 16 | Conditional likelihood over the three canonical actions → selected evidence branch → its calibrator | Base/Light/Full call counts 0/2/3 and CLI smoke checks |

## Calibration and inference boundary

```text
train_base     → base backbone + collaborative graph
calib_train    → action-specific evidence → K-fold calibrators → OOF benefits → router SFT
calib_train    → final action calibrators fitted on all calibration examples
held-out input → pre-action router → one evidence branch → selected calibrated prediction
held-out label → evaluation only
```

Final calibrator fits may be performed before or after cross-fitting: OOF models
are independent fold-local fits and never reuse final calibrator checkpoints.
Validation/test evidence is not materialized before routing. Light and Full have
separate calibration records, preventing collaborative evidence from influencing
Light's synthesized fields or normalization.

## Implementation Details

- **Syn operator:** preserve component scores, average confidence, encode normalized
  evidence direction and an adjustment decision. These are evidence features, not
  an agent-generated CTR probability.
- **Calibrators:** BCE logistic models with identical OOF/final preprocessing. Light
  uses base/hidden/path signals plus preference evidence; Full adds collaborative evidence.
- **Representation:** default DeepFM hidden dimension is 32; the tiny smoke model's
  eight dimensions are zero-padded. Larger hidden dimensions require extending
  `HIDDEN_COLUMNS` to match the backbone.
- **Router decision:** sum assistant-token negative log-likelihood for each canonical
  JSON action and select the minimum. This implements constrained action argmax,
  without length-normalized scores or heuristic action overrides.
- **Ties and margins:** exact utility ties favor Base, then Light. Default cost penalty,
  margin filtering and oversampling are disabled; their values are set in YAML.
- **Training parameters:** fold count, LoRA rank, learning rate and batch size are
  specified in the configuration files and training entry points.

Evidence-call counts are 0/2/3; adding one BRACE routing invocation gives 1/3/4
total calls for the routed Base/Light/Full branches. The uniform All-Full baseline
does not route and uses three evidence calls per impression. For action fractions
`p_B`, `p_L`, `p_F`, the normalized BRACE cost is `(1 + 2*p_L + 3*p_F) / 3`,
or total calls per 1K divided by 3,000 (Table 4). These are logical policy calls,
not measured latency, tokens, or energy.

Router prompts share the inference feature allowlist. Only allowed pre-action
fields are rendered; current labels and action outcomes are excluded before
formatting. The guard checks explicit field names rather than metadata text,
so ordinary titles such as "Independent Record Label" remain valid. Historical
feedback is permitted and rendered as past liked/disliked behavior.
