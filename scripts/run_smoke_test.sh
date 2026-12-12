#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${PACKAGE_ROOT}/src:${PYTHONPATH:-}"
export BRACE_RUN_DIR="${BRACE_RUN_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/brace-smoke.XXXXXX")}"
if [[ -n "$(ls -A "${BRACE_RUN_DIR}" 2>/dev/null)" ]]; then
  echo "Use an empty BRACE_RUN_DIR; previous runs are preserved." >&2
  exit 1
fi
mkdir -p "${BRACE_RUN_DIR}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1

cd "${PACKAGE_ROOT}"
python scripts/make_synthetic_data.py --output-dir "${BRACE_RUN_DIR}/synthetic"
python scripts/prepare_data.py --config configs/smoke_test.yaml
python scripts/train_base.py --config configs/smoke_test.yaml
python scripts/build_graph.py --config configs/smoke_test.yaml
python scripts/extract_paths.py --config configs/smoke_test.yaml --split all
python scripts/route_samples.py --config configs/smoke_test.yaml --split all
python scripts/generate_agent_evidence.py --config configs/smoke_test.yaml --split calib_train --backend mock
python scripts/train_calibrators.py --config configs/smoke_test.yaml
python scripts/build_router_labels.py --config configs/smoke_test.yaml
python scripts/build_router_sft_data.py --config configs/smoke_test.yaml
python scripts/predict_router.py --config configs/smoke_test.yaml --split test --demo_action base_only
python scripts/run_conditional_inference.py --config configs/smoke_test.yaml --split test --backend mock
python scripts/evaluate.py --config configs/smoke_test.yaml --split test

echo "Smoke test finished. Runtime artifacts are in ${BRACE_RUN_DIR}."
