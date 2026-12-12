<p align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="BRACE — Benefit-aware reasoning for calibrated CTR prediction">
</p>

<div align="center">

### A Sample-wise Benefit-aware Routing Framework<br>for Agentic Collaborative Evidence in CTR Prediction

**Ziyun Chen · Yuhan Wang · Junchao Zheng · Qing Xie · Lin Li · Yongjian Liu**  
Wuhan University of Technology

**AAAI 2027**

[**Method**](#method) &nbsp;·&nbsp; [**Quick Start**](#quick-start) &nbsp;·&nbsp; [**Method Details**](docs/method.md) &nbsp;·&nbsp; [**Reproduction**](docs/reproduction.md) &nbsp;·&nbsp; [**Citation**](#citation)

**Official Implementation**

</div>

> **When does reasoning help?** BRACE learns sample-wise action selection from
> cross-fitted calibration benefits, acquires the selected evidence, and delegates
> probability estimation to a trainable calibrator.

<table>
<tr>
<td width="33%" align="center"><strong>01 · Collaborative evidence</strong><br><sub>Signed support and conflict paths from a train-only interaction graph.</sub></td>
<td width="34%" align="center"><strong>02 · Benefit distillation</strong><br><sub>Out-of-fold prediction benefits become deployable routing supervision.</sub></td>
<td width="33%" align="center"><strong>03 · Conditional reasoning</strong><br><sub>Execute one evidence branch, then produce its calibrated CTR score.</sub></td>
</tr>
</table>

This repository provides the official implementation of BRACE, accepted at AAAI 2027.
**No dataset samples, cached agent records, predictions, checkpoints, or experimental
result tables are distributed.** The optional CPU smoke run generates disposable
synthetic inputs at runtime; all generated artifacts stay outside the source tree.

## Method

<p align="center"><img src="docs/assets/overview.svg" width="960" alt="Train-only graph and base signals feed benefit-aware routing, selected evidence acquisition and calibrated prediction."></p>

BRACE treats reasoning as **conditional evidence acquisition**. Specialized agents
organize preference and collaborative evidence; their outputs are feature-level
judgments, while action-specific calibrators estimate click probability.

| Action | Evidence acquired after routing | Evidence calls |
|:--|:--|:--:|
| **Base** · `base_only` | Reuse the base CTR prediction | **0** |
| **Light** · `light_agent` | Short-term intent + long-term preference | **2** |
| **Full** · `full_agent` | Preference evidence + collaborative support/conflict | **3** |

**Call-based cost.** BRACE adds one router call per impression. With action
fractions $p_B,p_L,p_F$, its cost relative to uniform All-Full is
$(1+2p_L+3p_F)/3$. All-Full uses three evidence calls and no router.

**Cross-fitted supervision.** For each calibration impression, action calibrators
trained on the other folds provide out-of-fold predictions:

$$B_i(a)=\ell(y_i,p_i^{\mathrm{base}})-\ell(y_i,\hat p_i^{a,\mathrm{OOF}}),\qquad a_i^*=\arg\max_{a\in\mathcal A}B_i(a).$$

**Deployable inference.** The routing policy uses pre-action representation $r_i$;
only the selected branch produces evidence and a calibrated probability:

$$\hat a_i=\arg\max_{a\in\mathcal A}\pi_\phi(a\mid r_i),\qquad\hat p_i=g_{\psi_{\hat a_i}}\!\left(q_i^{\hat a_i}\right).$$

For the base action, $\hat p_i=p_i^{\mathrm{base}}$. Router inputs include base
prediction/uncertainty/hidden representation, train-only path statistics, past
behavior, and candidate metadata. Current target labels, action losses, OOF benefits,
and generated agent evidence are excluded. [See the equation-to-code map →](docs/method.md)

## Quick Start

### Installation

Clone the repository and create the Conda environment:

```bash
git clone https://github.com/Ygier/BRACE.git
cd BRACE

conda env create -f environment.yml
conda activate AgentCTR
```

### Quick Verification

Run the unit tests and the CPU smoke test:

```bash
python -m pytest -q
bash scripts/run_smoke_test.sh
```

The smoke run generates temporary synthetic inputs, fits a small DeepFM and both
calibrators, constructs OOF benefits and SFT records, and exercises route-first
inference with mock evidence. Its fixed-action demo policy is explicitly labeled;
these outputs do not represent trained-LLM performance or paper results.

<details>
<summary><strong>Real-data and LLM execution</strong></summary>

Obtain the datasets and licensed model weights separately. Normalize an official,
locally downloaded MovieLens-100K release:

```bash
python scripts/import_ml100k.py --raw-dir /path/to/ml-100k
```

For GPU LLM execution, install `pip install -e ".[llm]"` in a separate environment
and set the path to **Llama-3.1-8B-Instruct**:

```bash
export LLM_MODEL_PATH=/path/to/Meta-Llama-3.1-8B-Instruct
bash scripts/run_full_pipeline.sh configs/full_ml100k.yaml --dry-run

BRACE_TRAIN_LLM_ROUTER=1 BRACE_PREDICT_LLM_ROUTER=1 \
  bash scripts/run_full_pipeline.sh configs/full_ml100k.yaml
```

The pipeline evaluates all actions on `calib_train` to form supervision, scores
canonical router actions by conditional likelihood, and executes only the chosen
agent branch on held-out impressions. `evaluate.py` joins target labels after
prediction. CiaoDVD and Amazon-DM use the same normalized input schema with their
corresponding YAML templates.

</details>

## Reproduction Scope

| Component | Implementation |
|:--|:--|
| **Temporal protocol** | 80/10/10 train/validation/test; latest 15% of eligible users' training interactions form `calib_train` |
| **Train-only graph** | Positive-neighborhood Jaccard links and observed signed interactions; path score is the product of its actual edges |
| **Action calibration** | Separate Light/Full evidence and BCE logistic calibrators; final fits use all `calib_train` |
| **OOF benefit targets** | Each calibration row is scored only by calibrators fitted on other folds |
| **Conditional execution** | Base skips evidence models; Light calls two agents; Full calls three; all actions share the same feature transform |

The implementation includes DeepFM, deterministic evidence synthesis, logistic
calibration and LoRA routing. Fold count and training hyperparameters are configured
in YAML. CPU tests and mock end-to-end execution are validated; real-weight GPU
runs and exact camera-ready table reproduction have not been validated.
[Protocol and resource details →](docs/reproduction.md) · [Validation record →](docs/validation.json)

## Code Map

| Core responsibility | Entry point |
|:--|:--|
| Signed collaborative paths | [`cf_graph/`](src/agentic_cf_ctr/cf_graph/) |
| Action-conditioned agent evidence and synthesis | [`conditional_evidence.py`](src/agentic_cf_ctr/agents/conditional_evidence.py) |
| Shared label-free calibration transform | [`feature_builder.py`](src/agentic_cf_ctr/models/calibrator/feature_builder.py) |
| OOF action utilities | [`oof_action_labels.py`](src/agentic_cf_ctr/routing/oof_action_labels.py) |
| Pre-action SFT inputs and action scoring | [`router_sft_data.py`](src/agentic_cf_ctr/routing/router_sft_data.py), [`score_router_actions.py`](scripts/score_router_actions.py) |
| Route → execute → calibrate | [`run_conditional_inference.py`](scripts/run_conditional_inference.py) |

## Citation

```bibtex
@inproceedings{chen2027brace,
  title     = {BRACE: A Sample-wise Benefit-aware Routing Framework for
               Agentic Collaborative Evidence in CTR Prediction},
  author    = {Chen, Ziyun and Wang, Yuhan and Zheng, Junchao and
               Xie, Qing and Li, Lin and Liu, Yongjian},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

<div align="center">

**BRACE** · Evidence reasoning meets benefit-aware inference  
<sub>Code follows the included <a href="LICENSE">MIT license</a>. Datasets, model weights and the paper retain their respective terms.</sub>

</div>
