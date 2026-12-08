# Reproducibility notes

Status labels: **VERIFIED** = actually run during packaging (2026-12-08) with the stated outcome;
**NOT RUN** = code present, not executed (needs a GPU, data or files that were not available);
**UNVERIFIED** = cannot be checked from the material in this package.

## 1. What was actually run during packaging

Environment: Linux sandbox, CPU only, no Hugging Face access, no GPU. No experiment in this package was
re-run on real models. Nothing below should be read as a reproduction of the report's headline results.

| Check | Result |
|---|---|
| `python -m compileall kore_code kore` | VERIFIED: all files compile (`kore_code/scripts/k7_tail.py` is a fragment that borrows `os` etc. from the job head; it is not meant to run alone) |
| KoBLEX corpus rebuild: dedupe `hierarchy+content` of `statute.jsonl` @ commit `1a2d225` | VERIFIED: 209,564 units, source file has 233,544 rows; `sha256("\n".join(DOCS))` equals the hash recorded in the real stage-1/3 result files (the score scripts assert this) |
| Gold mapping (`verification/rebuild_gold.py`, KoBLEX `contexts` → corpus index) | VERIFIED: identical to the key used for the recorded scoring (checked during packaging). Note: the script needs `secret/qsets_from_job.json` (query ids and texts taken from the job's embedded `QSETS`), which is not part of the package |
| Dev/test split file | VERIFIED: its hash equals the one recorded in the results (seed 20261121 as described in the report). The script that generated the split is **not recoverable**; only the resulting split file was available |
| `scripts/score_k3.py` on the recorded stage-3 result (`result_k3.json`, 226 queries) | VERIFIED: output identical to the recorded `logs/raw_stage3/score_out.txt` (0 differing lines) |
| `scripts/score_k1.py` on the recorded stage-1 result | VERIFIED with one caveat: identical except a style-breakdown table that needs `koblex_style.json` (not available), so those rows print as "unknown" |
| `scripts/make_k7.py` regenerates `kore_k7_job.py` | VERIFIED: byte-identical to the shipped file |
| `KORE_FAKE=1` run of `kore_k1b_job.py` (fake tiny models) | VERIFIED: ran to the end; tests the data flow only, results are meaningless |
| `KORE_FAKE=1` run of `kore_k3_job.py` | NOT COMPLETED: stops at stage S1 with `AssertionError ((3000, 64), 209564)` because this job ignores `KORE_FAKE_NDOCS`; a fake run needs full-size fake embeddings. Test-setup limitation, not investigated further |
| `KORE_FAKE=1` run of `kore_k7_job.py` | NOT COMPLETED: stops at T1 ("0 training texts") because `v7_train.zip` is absent. The v7 training/evaluation path therefore has **not** been executed at all in this package |
| `pip install --dry-run -r requirements.txt` (fresh venv) | VERIFIED: resolves with today's versions (not the versions of the original runs) |
| `python -m pytest -q` of the prototype library on GitHub | VERIFIED: 226 passed (repo state at the time of packaging); the tests are not shipped in the ZIP because they need repo-level files |

## 2. Reproduction recipe (what a reader would need to do; none of the GPU steps were re-run)

Layout assumed by the jobs: one output directory (`KORE_OUT_DIR`, default `~/kore_v5_step1`) that persists across jobs.

1. Stage 1 (needs ~24 GB GPU, several hours): `python kore_code/brev2/remote/kore_k1b_job.py`
   (clones KoBLEX at the pinned commit; writes `result.json` and `docs_qemb8.npy`). The wrapper `kore_code/brev2/remote/run_job2.sh` shows how it was launched.
2. Stage 2/3: `kore_k2_job.py`, then `kore_k3_job.py` in the same output directory (they reuse the document embeddings and write `result_k2.json`, `result_k3.json`).
3. Synthetic training data: run the two Kaggle cells in `kore_code/colab/` (Qwen3-4B-Instruct-2507 @ the pinned revision). Put the resulting `v7_train.zip` (and `v6_index.zip` if used) into the output directory. Generation is sampled text, so the exact 14,096-pair set of the report cannot be regenerated from this package.
4. v7: `kore_k7_job.py` (via `run_job7.sh`; training time is capped by `KORE_K7_TRAIN_SEC`, default 6000 s). Writes `result_k7.json` and `adapter_k7/`. For the human-authored-query stages, put the 120 queries in `khum.json` (`{id: text}`); this file is not distributed.
5. Scoring: put the gold mapping, split file and corpus metadata under `$KORE_WORK/secret` and `$KORE_WORK/v5`, then run e.g. `python kore_code/scripts/score_k3.py result_k3.json` or `score_k7.py result_k3.json result_k7.json`. Gold labels are intentionally kept out of the job result files.

Statistical rules in the scoring code: paired bootstrap with 5,000 resamples, `random.Random(0)`,
95% percentile interval; win if the lower bound > 0, loss if the upper bound < 0, otherwise inconclusive;
adoption thresholds +0.015 (paths without generation) and +0.03 (paths with generation), selected on the development half only.

## 3. Known gaps and limits

* **Code present but not re-run:** the human-query scorers and error analyses (`scoring/score_k7h.py`, `k7h_extra.py`, `analysis/`) need the private answer key and `result_k7h.json`; they are included as the team wrote them (paths and names only changed). Which script produces which report table is not documented by the team, so no one-to-one mapping is claimed.
* **Missing code:** the split-generation script and anything behind the timing/cost tables and the leakage audit. Mentions of these in the report cannot be tied to code in this package.
* **Verified:** the report's v7 synthetic numbers (0.761 dev, threshold 0.738, 0.771 test, +0.034 [−0.012, +0.083]) reproduce from `logs/raw_stage7/result_k7.json` with `score_k7.py` (2026-12-08).
* **Missing results:** the LoRA adapter, per-step training logs and loss curves (only four 250-step means are recorded), `result_k7h.json`, and the human-query answer key. The human-query numbers (0.518/0.452) are UNVERIFIED here.
* **Library versions** of the real runs are not recorded in the logs.
* **Stochasticity:** LoRA training was single-seed (`20261122`) with a wall-clock budget (100 min), so the number of optimizer steps depends on hardware speed; bit-identical retraining should not be expected.
* **Language:** comments, log messages and prompts inside the code are Korean (the data are Korean statutes and queries).
