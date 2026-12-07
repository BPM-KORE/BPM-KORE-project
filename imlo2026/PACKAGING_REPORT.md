# Packaging report: IMLO 2026 code submission (2026-12-08)

## What was done
* Recovered the research code from the team's archives (Drive zips and project documents): stage 1, 2, 3 and v7 GPU jobs, launchers, scorers, dev-set tools, Kaggle query-generation cells, and the early notebooks (extracted to `.py`).
* Applied minimal edits: hard-coded absolute paths became environment variables; team-member names inside comments became placeholders; `import os` added where needed. Every edit, with the hash of the original, is in `manifest.json` / `MANIFEST.md`.
* Built the submission ZIP `IMLO_Fall_2026_Python_Code.zip` (0.42 MiB, 80 files + manifest). SHA-256: `3fefd87b73baca88f8ee2b0def3050b7860f861a31441d7546f5b706cdd739df`. The ZIP is **not** committed to this repository.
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
