# Packaging report: IMLO 2026 code submission (2026-12-08)

## What was done
* Recovered the research code from the team's archives (Drive zips and project documents): stage 1, 2, 3 and v7 GPU jobs, launchers, scorers, dev-set tools, Kaggle query-generation cells, and the early notebooks (extracted to `.py`).
* Applied minimal edits: hard-coded absolute paths became environment variables; team-member names inside comments became placeholders; `import os` added where needed. Every edit, with the hash of the original, is in `manifest.json` / `MANIFEST.md`.
* Built the submission ZIP `IMLO_Fall_2026_Python_Code.zip` (about 1.0 MiB, 99 files incl. manifest; updated 2026-12-08 after the team's analysis, scoring and v7 result files were supplied). SHA-256: `f0ae893be897553c29f3ea6c1f414a8ad79b211caf4fd0db1c19059066d54e78`. The ZIP is **not** committed to this repository.
* Added this research code, documents and an English README to the repository on a feature branch. History and earlier files are untouched (the Korean README was renamed to `README.ko.md`).

## What was verified (details in `REPRODUCIBILITY.md`)
* The ZIP extracts identically to the staged tree, passes `unzip -t`, and every file matches its hash in `manifest.json`; all Python files compile; no secret patterns were found.
* KoBLEX corpus rebuild (209,564 units, 608 laws), gold mapping and split hashes agree with the recorded results.
* `score_k3.py` reproduces the recorded stage-3 score output with 0 differing lines; `score_k1.py` reproduces stage 1 except an optional table whose input was unavailable.
* `make_k7.py` regenerates `kore_k7_job.py` byte-for-byte; `python -m pytest -q` passes (226 tests) on this branch.
* `requirements.txt` resolves in a fresh virtual environment (dry-run).

## What is not done / not verified
* No GPU stage was re-run. The v7 training and evaluation path was never executed end-to-end in this packaging (no GPU, no training data).
* Not recoverable: human-authored-query scoring code, dev/test split generator, analysis scripts for report Sections 5–8, v7 result files, timing/cost logs. Report numbers depending on them are unverified (`REPORT_CODE_MAPPING.md`).
* Report vs. code open items: "55,347 articles" could not be reproduced (a recount under one definition gave 41,458); the stage-1 value 0.704 vs. 0.7028 seen in a check is unexplained; v4's 0.579 and the pilot-set figures are not checkable.
* Library versions of the original runs were not recorded.


## Update 2026-12-08 (second packaging)
* Added `analysis/`, `scoring/`, `data_prep/`, `question_generation/`, `brev1/` and `logs/raw_stage7/` (team code and the recorded `result_k7.json`). Only paths, `import os` and personal names were edited; original hashes are in `manifest.json`.
* Re-scored the recorded v7 result with `score_k7.py`: the synthetic-query numbers in the report reproduce (dev 0.761 vs threshold 0.738; test 0.771 vs 0.737, +0.034 [-0.012, +0.083]). Human-query numbers remain unverified (answer key and `result_k7h.json` not available).
