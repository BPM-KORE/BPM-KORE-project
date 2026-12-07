# KORE: Knowledge Orchestration & Retrieval Engine

KORE is a student research project on retrieval for language models. This repository holds two layers of work:

1. **`kore/`: the early prototype library** (Oct 2026): a standard-library-only knowledge-selection framework with BM25
   retrieval, an experiment runner, labeling and evaluation tools. It runs on a CPU.
2. **`imlo2026/`: the research code behind the IMLO 2026 report** (Nov 2026), *"Closing the Expert–Non-Expert AI Gap:
   Bottleneck Migration and Human-Authored Query Evaluation in Statutory Retrieval"*. It evaluates a two-stage pipeline
   (Qwen3-Embedding-8B top-100 → Qwen3-Reranker-8B) on the KoBLEX Korean statute benchmark, and a LoRA-fine-tuned
   reranker (v7) trained on LLM-synthesized everyday-language queries.

The earlier Korean README is kept as [`README.ko.md`](README.ko.md); the other Korean documents (`docs/`, `team/`,
`claude/`) are unchanged. Nothing from the earlier development history was removed.

> **Status and honesty note.** The IMLO code was recovered from the team's archives and added with only path/name edits.
> The full GPU experiments were **not re-run** when it was added. Scoring code for stages 1 and 3 was re-run on the
> recorded raw results and reproduced the recorded outputs. The code that scored the 120 human-authored queries, the
> dev/test split generator, and the v7 result files were not recoverable, so those report numbers are **unverified**
> here. See [`imlo2026/REPORT_CODE_MAPPING.md`](imlo2026/REPORT_CODE_MAPPING.md) for a statement-by-statement table and
> [`imlo2026/REPRODUCIBILITY.md`](imlo2026/REPRODUCIBILITY.md) for what was and was not run.
> The prototype's own hypotheses (H1–H3) remain unproven; sample data in `data/` is for plumbing tests only.

## Repository layout

```
kore/                 early prototype library (stdlib only): schemas, io, BM25 retrieval, selectors, evaluation, runner, CLI
tests/                pytest suite for the prototype library (226 tests)
configs/, data/       prototype configs and tiny sample data (not research results)
notebooks/, docs/, team/, claude/, experiments/   earlier notebooks, notes and experiments (mostly Korean)
imlo2026/             research code for the IMLO 2026 report
  kore_code/
    brev2/remote/     GPU jobs: kore_k1b_job.py (stage 1), kore_k2_job.py (stage 2), kore_k3_job.py (stage 3), kore_k7_job.py (v7)
    brev2/scripts/    launchers and result verifiers for the rented GPU instance
    scripts/          scoring (score_k1/k2/k3/k7), independent recomputation (recalc_k*), job builders (make_k1b, make_k7)
    v5/               corpus metadata / citation graph, dev-set tools, prompts for synthetic query construction
    colab/            Kaggle cells that generate synthetic training queries
    early_prototypes/ the v2, v3, v4, v6 notebooks, code cells extracted verbatim
    verification/     gold-mapping rebuild script (used to check the scorer's inputs)
  logs/               recorded run logs and score outputs of stages 1, 1b/2, 3
  configs/experiment_constants.json   constants read from the code, with source lines
  REPRODUCIBILITY.md, REPORT_CODE_MAPPING.md, MANIFEST.md, manifest.json, requirements.txt
```

Paths inside `imlo2026/manifest.json` are relative to the submission ZIP root: `kore/`, `configs/` and `pyproject.toml`
appear there too, and live at this repository's root. The ZIP itself is a separate submission artifact and is not stored in git.

## Environment and installation

* Python 3.10+. The prototype library and its tests need no third-party packages beyond `pytest`:
  ```bash
  pip install -e ".[dev]"
  python -m pytest -q          # 226 passed when this README was written
  ```
* The IMLO research code needs `imlo2026/requirements.txt` (numpy, scipy, scikit-learn, torch, transformers>=4.51, peft, accelerate,
  huggingface_hub, jinja2). These are lower bounds; the exact versions of the original GPU runs were not recorded.
  GPU stages ran on an NVIDIA L4 (24 GB); query generation ran on a Kaggle T4. Scoring scripts need no GPU.
* Environment variables used by the research code: `KORE_OUT_DIR`, `KORE_KOBLEX_DIR` (GPU jobs), `KORE_WORK`
  (working directory with gold mapping, split and corpus metadata for the scorers), `KORE_KOBLEX_SRC`, `KORE_FAKE=1`
  (tiny fake models; tests plumbing only).

## Running the retrieval pipeline (research code)

```bash
cd imlo2026/kore_code
# 1. Stage 1: corpus (209,564 KoBLEX statutory units), embeddings, baselines   [GPU]
python brev2/remote/kore_k1b_job.py
# 2. Stage 2 / 3: candidate paths + reranking of all candidates                [GPU]
python brev2/remote/kore_k2_job.py ; python brev2/remote/kore_k3_job.py
# 3. Scoring against gold labels (kept outside the job outputs)
KORE_WORK=/path/to/work python scripts/score_k3.py result_k3.json
```

The jobs resume after an interruption and write to `KORE_OUT_DIR` (default `~/kore_v5_step1`). They clone KoBLEX at the pinned commit.

## Running v7 training and evaluation (research code)

1. Generate training texts with `colab/v7_train_gen_kaggle_cell.py` (and optionally `colab/v6_index_gen_kaggle_cell.py`) on a Kaggle GPU;
   put `v7_train.zip` / `v6_index.zip` in `KORE_OUT_DIR`.
2. `python brev2/remote/kore_k7_job.py` (needs `result_k3.json` and the document embeddings from stage 3). It LoRA-trains Qwen3-Reranker-8B
   (r=16, alpha=32, q/k/v/o, lr 1e-4, seed 20261122, 6,000 s budget), reranks candidates, and, if `khum.json` exists, the human-authored queries.
3. `python scripts/score_k7.py result_k3.json result_k7.json`.

`kore_k7_job.py` is generated by `scripts/make_k7.py` (first 366 lines of the k3 job + `scripts/k7_tail.py`); regenerating it reproduces the file byte-for-byte.
**The v7 path has not been executed end-to-end in this repository**: no GPU was available, and the training data and result files were not recoverable.

## Experiment method and reproducibility

* Data: KoBLEX (226 questions in expert and everyday-language versions); a 3-stage LLM pipeline builds synthetic everyday queries; 120 human-authored queries were written blind by two team members.
* Split: 113 dev / 113 test, seed 20261121. Selection and thresholds use dev only; the test half is accessed under preregistered rules.
* Metric: Recall@10 (share of gold articles in the top 10); paired bootstrap, 5,000 resamples, `random.Random(0)`, 95% percentile CI;
  win if the lower bound is above 0, loss if the upper bound is below 0, otherwise inconclusive.
* Comparison: strongest public baseline = Qwen3-Embedding-8B (top 100) + Qwen3-Reranker-8B.
* Reproduction status per statement: `imlo2026/REPORT_CODE_MAPPING.md`.

## Data and model sources and terms

| Item | Source | Terms |
|---|---|---|
| KoBLEX | https://github.com/daehuikim/KoBLEX @ `1a2d225be33a70ebf91e2b6369acf27551dcfbb4` | CC BY-NC 4.0; not redistributed here |
| Qwen3-Embedding-8B, Qwen3-Reranker-8B, Qwen3-4B-Instruct-2507 (rev. `cdbee75f…`) | Hugging Face `Qwen/…` | Apache-2.0 per model cards |
| Other small models used in ablations (Qwen3 4B/0.6B, bge-m3, bge-reranker-v2-m3) | Hugging Face | licences not re-checked |
| Synthetic training texts, human-authored queries, gold labels, split file | team-generated | not in this repository |

## Implemented vs. not yet reproduced

| Implemented and present | Present but not re-run here | Not present / unverified |
|---|---|---|
| Prototype library and tests (226 pass); stage 1/2/3 jobs; scorers and recomputation scripts; v7 job and generator scripts; early notebooks | All GPU stages; Kaggle query generation; v7 training | Human-query scorer; split-generation script; v7 result files and adapter; timing/cost logs; leakage and error-analysis scripts |

## Other documents

[`README.ko.md`](README.ko.md) (earlier Korean README with prototype commands) · [`docs/CONTRACT.md`](docs/CONTRACT.md) · [`docs/DECISIONS.md`](docs/DECISIONS.md) ·
[`docs/PROTOCOL.md`](docs/PROTOCOL.md) · [`imlo2026/PACKAGING_REPORT.md`](imlo2026/PACKAGING_REPORT.md)
