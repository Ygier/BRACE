#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/full_ml100k.yaml}"
DRY_RUN="${2:-}"
AGENT_BACKEND="${BRACE_AGENT_BACKEND:-transformers}"
if [[ "${DRY_RUN}" == "--dry-run" ]]; then
  AGENT_BACKEND="transformers"
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${PACKAGE_ROOT}/src:${PYTHONPATH:-}"

cd "${PACKAGE_ROOT}"
if [[ "${DRY_RUN}" == "--dry-run" ]]; then
  python scripts/validate_full_pipeline.py --config "${CONFIG}"
  echo "Full pipeline dry-run finished. No model weights, data files, or LLM calls were loaded."
  exit 0
fi

python scripts/prepare_data.py --config "${CONFIG}"
python scripts/train_base.py --config "${CONFIG}"
python scripts/build_graph.py --config "${CONFIG}"
python scripts/extract_paths.py --config "${CONFIG}" --split all
python scripts/route_samples.py --config "${CONFIG}" --split all
python scripts/generate_agent_evidence.py --config "${CONFIG}" --split calib_train --backend "${AGENT_BACKEND}"
python scripts/train_calibrators.py --config "${CONFIG}"
python scripts/build_router_labels.py --config "${CONFIG}"
python scripts/build_router_sft_data.py --config "${CONFIG}"

if [[ "${BRACE_TRAIN_LLM_ROUTER:-0}" == "1" ]]; then
  python scripts/train_router.py --config "${CONFIG}"
fi

if [[ "${BRACE_PREDICT_LLM_ROUTER:-0}" == "1" ]]; then
  python scripts/score_router_actions.py --config "${CONFIG}" --split val
  python scripts/score_router_actions.py --config "${CONFIG}" --split test
  python scripts/run_conditional_inference.py --config "${CONFIG}" --split test --backend "${AGENT_BACKEND}"
  python scripts/evaluate.py --config "${CONFIG}" --split test
else
  echo "Router SFT data is ready. Set BRACE_TRAIN_LLM_ROUTER=1 to train the LLM Router."
  echo "After training, set BRACE_PREDICT_LLM_ROUTER=1 to run LLM Router inference and evaluation."
fi

echo "Pipeline finished with Agent backend: ${AGENT_BACKEND}."
echo "For reported full experiments, use LLM-generated Agent evidence and the SFT BRACE Router adapter."
