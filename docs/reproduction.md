# Reproduction Guide

## Code-only distribution

No CSV/JSONL sample files, real user histories, cached agent evidence, empirical
results, trained weights, or dataset-derived figures are included. Unit tests
construct small synthetic values in memory. `make_synthetic_data.py` creates new
seeded synthetic inputs only when the smoke workflow is executed; the directory
and all resulting predictions remain outside the source tree.

## Public-data interface

Obtain datasets under their original terms and supply the normalized schema:

| File | Required columns |
|:--|:--|
| `users.csv` | `user_id`, `age`, `gender`, `occupation` |
| `items.csv` | `item_id`, `candidate_title`, `candidate_genres`, `candidate_year` |
| `interactions.csv` | `user_id`, `item_id`, `rating`, `timestamp` |

Genres are pipe-separated, timestamps are numeric, and IDs match across tables.
For missing demographics, use `unknown` and age `0`. The MovieLens importer reads
`u.user`, `u.item`, `u.genre`, and `u.data` from a separately obtained official release.
CiaoDVD and Amazon-DM use the same normalized interface with dataset-specific raw adapters.

Ratings 4–5 become positive, 1–2 negative, and 3 is discarded. Global temporal
80/10/10 splits are followed by an internal per-user holdout of the latest 15% of
eligible training interactions. Historical behavior precedes each target timestamp;
only `train_base` interactions enter the collaborative graph.

## Minimal execution

```bash
conda activate AgentCTR
pip install -e ".[dev]"
python -m pytest -q
bash scripts/run_smoke_test.sh
```

The default smoke policy selects Base; tests separately verify Light and Full
execution. A mock evidence backend exercises the same prompt, parser, synthesis
and calibration interfaces without loading model weights. Mock outputs and a
fixed-action policy do not measure the paper's trained LLM performance.

## GPU execution

Use a separate CUDA environment with `pip install -e ".[llm]"`. Obtain a licensed
local Llama-3.1-8B-Instruct model and export `LLM_MODEL_PATH`.

```bash
python scripts/import_ml100k.py --raw-dir /path/to/ml-100k
bash scripts/run_full_pipeline.sh configs/full_ml100k.yaml --dry-run
BRACE_TRAIN_LLM_ROUTER=1 BRACE_PREDICT_LLM_ROUTER=1 \
  bash scripts/run_full_pipeline.sh configs/full_ml100k.yaml
```

Only calibration evidence is generated exhaustively. Held-out routing decisions
are computed before `run_conditional_inference.py` calls the selected agents.
`evaluate.py` joins held-out outcomes after prediction and reports AUC, LogLoss,
action distribution and logical call costs. Base inference loads no evidence model.
Normalized cost divides BRACE total calls, including one router call per sample,
by the uniform All-Full baseline of 3,000 evidence calls per 1K samples.

The full templates configure DeepFM with
embedding dimension 16, DNN `[64,32]`, maximum history 50, Adam learning rate
`0.001`, batch size 256 and validation-AUC selection. Fold count and LoRA
hyperparameters are specified in the configuration files. Full experiments require
separately obtained datasets and model weights; checkpoints and multiple-seed
experiment archives are not bundled.

`docs/validation.json` records the local checks performed. Real-weight GPU training
and exact camera-ready metric reproduction are not validated by mock CPU tests.
