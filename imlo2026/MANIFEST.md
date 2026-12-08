# Manifest

Built 2026-12-08. 97 files, 68 Python files (1388 KiB of Python).

`manifest.json` has the SHA-256 of every file. Files recovered from the team's archives list their origin and the hash of the original; `modified_for_packaging` files differ from the original only in the edits listed below (hard-coded absolute paths replaced by environment variables; team-member names in comments replaced by placeholders; `import os` added where needed).

`kore/`, `configs/` (except `experiment_constants.json`) and `pyproject.toml` are the unmodified early-prototype library from the GitHub repo (commit `3979384`).

## Modified files

| File | Edit |
|---|---|
| `kore_code/colab/v6_index_gen_kaggle_cell.py` | '[team-member names]' -> 'ME 를 0, 1, 2' |
| `kore_code/scripts/human_intake7.py` | '[team-member names]' -> '<writer1.txt> <writer2.txt> <writer3.txt>'; '"/home/claude/work/out/khum.json"' -> 'os.path.join(os.environ.get("KORE_WORK","work"),"out","khum.'; '"/home/claude/work/secret/koblex_human60.json"' -> 'os.path.join(os.environ.get("KORE_WORK","work"),"secret","ko'; added 'import os' |
| `kore_code/scripts/k3_explore.py` | '"/home/claude/work"' -> 'os.environ.get("KORE_WORK", "work")'; added 'import os' |
| `kore_code/scripts/make_k7.py` | "W = '/home/claude/work'" -> "import os\nW = os.environ.get('KORE_PKG', os.path.dirname(os."; "open(f'{W}/brev2/remote/kore_k7_job.py', 'w', en" -> "open(os.environ.get('KORE_K7_OUT', f'{W}/brev2/remote/kore_k" |
| `kore_code/scripts/recalc_k3.py` | "'/home/claude/work/real3/result_k3.json'" -> 'sys.argv[1]'; "'/home/claude/work/secret/koblex_rebuilt.json'" -> "os.path.join(os.environ.get('KORE_WORK','work'),'secret','ko"; "'/home/claude/work/secret/koblex_split.json'" -> "os.path.join(os.environ.get('KORE_WORK','work'),'secret','ko"; added 'import os' |
| `kore_code/scripts/score_k1.py` | '"/home/claude/ext/KoBLEX/experiments/source/stat' -> 'os.path.join(os.environ.get("KORE_KOBLEX_SRC", "KoBLEX/exper'; 'os.environ.get("KORE_WORK", "/home/claude/work")' -> 'os.environ.get("KORE_WORK", "work")' |
| `kore_code/scripts/score_k2.py` | '"/home/claude/work/v5/dev_final.json"' -> 'os.path.join(os.environ.get("KORE_WORK", "work"), "v5", "dev'; added 'import os' |
| `kore_code/scripts/score_k3.py` | '"/home/claude/work"' -> 'os.environ.get("KORE_WORK", "work")'; added 'import os' |
| `kore_code/scripts/score_k7.py` | '"/home/claude/work"' -> 'os.environ.get("KORE_WORK", "work")'; added 'import os' |
| `kore_code/v5/v5_corpus_graph.py` | '"/home/claude/ext/KoBLEX/experiments/source/stat' -> 'os.path.join(os.environ.get("KORE_KOBLEX_SRC", "KoBLEX/exper'; added 'import os' |
| `kore_code/v5/v5_dev_eval.py` | '"/home/claude/ext/KoBLEX/experiments/source/stat' -> 'os.path.join(os.environ.get("KORE_KOBLEX_SRC", "KoBLEX/exper'; added 'import os' |
| `kore_code/v5/v5_dev_seeds.py` | '"/home/claude/ext/KoBLEX/experiments/source/stat' -> 'os.path.join(os.environ.get("KORE_KOBLEX_SRC", "KoBLEX/exper'; added 'import os' |
| `kore_code/verification/rebuild_gold.py` | 'KB = "/home/claude/ext/KoBLEX/experiments/source' -> 'import os\nKB = os.environ.get("KORE_KOBLEX_SRC", "KoBLEX/exp' |

## Python files

| File | Lines | Role |
|---|---|---|
| `kore/__init__.py` | 11 |  |
| `kore/__main__.py` | 5 |  |
| `kore/blind.py` | 253 |  |
| `kore/cli.py` | 533 |  |
| `kore/dense.py` | 156 |  |
| `kore/doctor.py` | 57 |  |
| `kore/evaluation.py` | 151 |  |
| `kore/generation.py` | 284 |  |
| `kore/ingest.py` | 256 |  |
| `kore/io.py` | 342 |  |
| `kore/knowledge_graph.py` | 76 |  |
| `kore/labeling.py` | 296 |  |
| `kore/memory.py` | 52 |  |
| `kore/pipeline.py` | 429 |  |
| `kore/retrieval.py` | 94 |  |
| `kore/retrieval_eval.py` | 108 |  |
| `kore/schemas.py` | 84 |  |
| `kore/screen.py` | 137 |  |
| `kore/selector.py` | 154 |  |
| `kore/splits.py` | 86 |  |
| `kore/stats.py` | 189 |  |
| `kore/tokenize.py` | 83 |  |
| `kore/tuning.py` | 82 |  |
| `kore_code/analysis/analyze.py` | 102 |  |
| `kore_code/analysis/kappa.py` | 18 |  |
| `kore_code/analysis/materials.py` | 87 |  |
| `kore_code/analysis/parser_vs_8b.py` | 27 |  |
| `kore_code/analysis/r4.py` | 95 |  |
| `kore_code/analysis/r5.py` | 79 |  |
| `kore_code/brev1/remote/kore_k1_job.py` | 721 |  |
| `kore_code/brev2/remote/kore_k1b_job.py` | 757 | stage 1 job |
| `kore_code/brev2/remote/kore_k2_job.py` | 452 | stage 2 job |
| `kore_code/brev2/remote/kore_k3_job.py` | 526 | stage 3 job |
| `kore_code/brev2/remote/kore_k7_job.py` | 729 | v7 job (generated) |
| `kore_code/brev2/scripts/verify_k7.py` | 45 |  |
| `kore_code/brev2/scripts/verify_result.py` | 89 |  |
| `kore_code/colab/v6_index_gen_kaggle_cell.py` | 166 |  |
| `kore_code/colab/v7_train_gen_kaggle_cell.py` | 175 |  |
| `kore_code/data_prep/human_intake120.py` | 33 |  |
| `kore_code/data_prep/human_intake120k.py` | 38 |  |
| `kore_code/data_prep/make_human120.py` | 46 |  |
| `kore_code/early_prototypes/v2_experiment.py` | 377 |  |
| `kore_code/early_prototypes/v3_experiment.py` | 444 |  |
| `kore_code/early_prototypes/v4_compare.py` | 537 |  |
| `kore_code/early_prototypes/v6_index_questions.py` | 96 |  |
| `kore_code/question_generation/check_easy.py` | 19 |  |
| `kore_code/question_generation/easy120.py` | 123 |  |
| `kore_code/scoring/k7_extra.py` | 122 |  |
| `kore_code/scoring/k7h_extra.py` | 73 |  |
| `kore_code/scoring/score_k7h.py` | 102 |  |
| `kore_code/scripts/human_intake7.py` | 29 | human-query intake |
| `kore_code/scripts/k1_explore.py` | 49 | exploratory analysis |
| `kore_code/scripts/k2_template.py` | 452 | k2 job template |
| `kore_code/scripts/k3_explore.py` | 60 | exploratory analysis |
| `kore_code/scripts/k7_tail.py` | 367 | v7 job tail (fragment) |
| `kore_code/scripts/make_k1b.py` | 87 | builds k1b job |
| `kore_code/scripts/make_k7.py` | 24 | builds k7 job |
| `kore_code/scripts/recalc_k1.py` | 265 | independent recomputation |
| `kore_code/scripts/recalc_k3.py` | 148 | independent recomputation |
| `kore_code/scripts/score_k1.py` | 295 | stage-1 scoring |
| `kore_code/scripts/score_k2.py` | 84 | stage-2 scoring |
| `kore_code/scripts/score_k3.py` | 115 | stage-3 scoring |
| `kore_code/scripts/score_k7.py` | 102 | v7 scoring |
| `kore_code/v5/check_result.py` | 61 |  |
| `kore_code/v5/v5_corpus_graph.py` | 69 |  |
| `kore_code/v5/v5_dev_eval.py` | 57 |  |
| `kore_code/v5/v5_dev_seeds.py` | 59 |  |
| `kore_code/verification/rebuild_gold.py` | 55 | gold rebuild (verification) |
