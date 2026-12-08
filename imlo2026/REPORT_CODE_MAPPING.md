# Report ↔ code mapping and verification status

Report: *Closing the Expert–Non-Expert AI Gap …* (IMLO 2026, dated Dec 7, 2026), 12 pages.
This table compares the report's statements with the code and recorded outputs available in this package.
Nothing was edited to make code and report agree. Where a statement could not be checked, it is marked **UNVERIFIED**.

Status: **CONFIRMED** (recomputed or read directly from code/records in this packaging) ·
**CONSISTENT** (code/records agree in structure or within rounding; not independently recomputed) ·
**UNVERIFIED** (no code or result file available) · **DIFFERS** (mismatch found).

## A. Data and benchmark (Section 3)

| Report statement | Code / evidence | Status |
|---|---|---|
| KoBLEX, 209,564 statutory units after deduplication | `kore_k1b_job.py` and the score scripts dedupe `hierarchy+content`; recomputed from the KoBLEX commit `1a2d225` (233,544 rows → 209,564); corpus hash matches the recorded results | CONFIRMED |
| 608 statutes | hierarchy prefix recount → 608 distinct law names | CONFIRMED |
| 55,347 articles | my recount of distinct (law, article-number) pairs gives 41,458; the report's counting rule is not documented anywhere in the code | UNVERIFIED (not reproduced) |
| 226 cases, each linked to 1–3 gold articles | gold file: 226 cases; 55 with 1, 125 with 2, 46 with 3 gold articles | CONFIRMED |
| Dev 113 / test 113 split, seed 20261121 | split file has exactly 113 dev + 113 test; its hash matches the recorded results. Split-generating script not found | CONSISTENT (rule unverified) |
| Three query datasets (expert, LLM-synthesized lay, human-authored) | expert + LLM lay queries embedded as `QSETS` in the jobs; 3-stage card pipeline prompts in `kore_code/v5/prompts/` | CONSISTENT |
| 120 human-authored queries (84 test / 36 dev), written blind | query texts and the code that scored them are not in the package | UNVERIFIED |
| "32 Python modules, 0.34 MB … verified against backup hashes" | this ZIP's own module count/size is in `MANIFEST.md`; the hash verification procedure behind the sentence was not found | UNVERIFIED |

## B. Pipeline and models (Sections 3–5)

| Report statement | Code / evidence | Status |
|---|---|---|
| Baseline = Qwen3-Embedding-8B (top 100) + Qwen3-Reranker-8B | `QEMB8, QRR8` and `DEPTH = 100` in `kore_k3_job.py`/`kore_k7_job.py` | CONFIRMED |
| Reranker prompt/instruction | `TASK_A = "Given a web search query, retrieve relevant passages that answer the query"`, document text cut at 1,500 characters (`RERANK_CHARS`) | CONFIRMED |
| LoRA on Qwen3-Reranker-8B | `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=q/k/v/o_proj)`, lr 1e-4, warmup 30, maxlen 768, seed 20261122, `TRAIN_SEC=6000` (100 min) | CONFIRMED (hyper-parameters as written in code) |
| Shuffled 14,096 synthetic query–article pairs, seed 20261122 | `train.counts` in the recorded `result_k7.json` (`logs/raw_stage7/`): 7,909 long single + 2,663 long pair + 3,524 short = 14,096 (`kaggle_raw` = 11,000 texts, of which 10,572 are in the long pool). The number is recorded by the job, not re-derived here | CONFIRMED (recorded in result file) |
| Trained on 3,220 pairs (23%), loss 0.86 → 0.20–0.25 | `result_k7.json`: `queries_seen` = 3,220 (22.8% of 14,096), `train_seconds` 6,005; loss recorded only as four 250-step means 0.358, 0.2505, 0.233, 0.2344. The value 0.86 (and any first-step loss) is **not** in the file; the 0.20–0.25 range is only roughly consistent (0.233–0.2505) | CONFIRMED (3,220) / UNVERIFIED (0.86) |
| v7 = trained reranker applied to top-50 candidates | `kore_k7_job.py` has stages T4 (top-100) and T5 (rest); `SUB_DEPTH = 50`; selection logic in `score_k7.py` | CONSISTENT |
| Candidate paths (sub, rw, hop2, idx, nbr, follow, q4) | `TAKE = {q:100, q4:50, sub:30, rw:30, hop2:30, idx:60}` and path code in the k3 job | CONFIRMED |
| Generator = Qwen3-4B-Instruct-2507 (pinned revision) | `GEN_MODEL, GEN_REV` in the jobs | CONFIRMED |

## C. Evaluation rules and early results (Sections 3–4)

| Report statement | Code / evidence | Status |
|---|---|---|
| Recall@10 = mean share of gold articles in top 10 | `r10` in the score scripts | CONSISTENT |
| Paired bootstrap, 5,000 resamples, win/inconclusive/loss on CI vs 0 | `boot()`: `random.Random(0)`, 5,000 resamples, 95% percentile interval | CONFIRMED |
| Dev thresholds (+0.015 / +0.03) | `TH` in `score_k3.py`/`score_k7.py` | CONFIRMED |
| BM25 expert 60.3% vs lay 18.7%; strongest pipeline leaves lay 13.7 pp behind | stage-1 score output: BM25 expert 0.603, lay 0.187; 8B pair expert 0.841, lay 0.704 (0.841 − 0.704 = 0.137) | CONFIRMED |
| Stage-1 8B-pair lay Recall@10 = 0.704 | scorer output 0.704; a value of 0.7028 was also seen in checks made during packaging and the 0.001 difference was not explained | CONSISTENT (unexplained rounding-size difference) |
| v4 Recall@10 0.579 vs baseline 0.704 (Loss); standard RAG 0.455 | v4 result file not available; 0.704 confirmed above | UNVERIFIED (0.579) |
| Pilot: v4 matched baseline at Recall@3 0.888 on 116 items | pilot data were removed from the public repo (licence); only the notebook code is here | UNVERIFIED |
| Qwen3-Emb-8B alone 72.9% at top 20; blends lower it to 64.5%, rewriting to 57.1% | stage-1 output contains a 0.729 entry; the other two ablation figures were not located | UNVERIFIED (partly) |
| v6 dev 0.706 → 0.723 with idx (gate +0.015, "cleared by +0.001") | stage-3 dev output: depth-100 0.706, +idx 0.723 (+0.017 rounded; exact margin not recomputed) | CONSISTENT |
| Test: baseline 0.737; v6 − baseline +0.000 [−0.009, +0.009]; 111/113 ties | stage-3 output: 0.737; +0.000 [−0.009, +0.009], 1 up / 1 down (so 111 ties) | CONFIRMED |
| v6-Zero − baseline = −0.171 | stage-3 output: −0.171 [−0.246, −0.094] | CONFIRMED |
| Embedding-only synthetic test Recall@10 0.631 (Table 6) | stage-3 output 0.631 | CONFIRMED |
| Table 3 stage-by-stage retention (222 dev gold articles) | analysis script not found; dev "candidate pool contains gold" = 0.838 matches the lower ceiling quoted (0.838–0.907) | UNVERIFIED (Table 3 counts) |

## D. v7 results and later analyses (Sections 5–8) — code and results not recoverable

| Report statement | Status |
|---|---|
| v7 dev 0.761 (threshold 0.738); synthetic test 0.771 (+0.034 [−0.012, +0.083]); MRR, Hit@10, nDCG@10 numbers | Re-scored 2026-12-08 with `scripts/score_k7.py` from the team-supplied `result_k7.json` and the stage-3 `result_k3.json` (output in `logs/raw_stage7/score_out_k7_synthetic.txt`): dev depth-50 trained = 0.761; best untrained config 0.723 + 0.015 = 0.738 → adopted; test 0.771 vs strongest opponent 0.737, +0.034 [−0.012, +0.083], 17 up / 11 down, inconclusive; MRR +0.145 [+0.085, +0.206]. Hit@10 / nDCG@10 were not checked individually | CONFIRMED (Recall@10, CI, MRR); other metrics not checked |
| Human-authored: 0.518 vs 0.452 (+0.065, CI [+0.028, +0.109], 14 up / 2 down / 68 tied), Bonferroni, cluster, exclusions | The scorer is now included (`scoring/score_k7h.py`, `scoring/k7h_extra.py`, `analysis/*.py`). The 120-query scores exist in `result_k7.json` (`rr8`, `rr8T`, `khum`) but re-scoring needs the private answer key (`key_비공개.json`, hid → kid) and the later `result_k7h.json`, which were not supplied; `score_k7.py` stops with FileNotFoundError at its human-query part for the same reason | UNVERIFIED (code present, inputs missing) |
| LLM → human drop 0.806 → 0.518 (28.8 pp) | needs the human-query scores (see above); 0.806 not located in the synthetic output either | UNVERIFIED |
| Leakage audit (3-gram overlap 0.143; seen/unseen statutes) | UNVERIFIED |
| Depth-controlled comparison (k = 50 vs 100), error tracing (146/20/3/5/47 of 221), Table 5 breakdown | UNVERIFIED |
| Word-overlap 0.125 vs 0.115, length 71 vs 124 chars, ≤39-char queries 0.357, tertiles, statute-type splits | UNVERIFIED |
| ParSeR comparison (0.372 / 0.633 / 0.721; baseline 0.583 at top 2) | UNVERIFIED |
| Latency (~11.7 s → ~6.3 s, −46.2%) and cost (~$2.7 → ~$1.5 per 1,000 queries, −44.4%; L4 at $0.845/h) | UNVERIFIED: no timing log for v7. Stage-1 job records timings and `brev2/CHANGELOG.md` lists costs of earlier stages, but not these figures. The $0.845/h L4 rate comes from the team's project documents, not from this code |
| Abstention (bottom-20% threshold), miss rates by k | UNVERIFIED |
| Table 2 test-access log (dates, 3 accesses) | Process record, not code. The recorded outputs are consistent with the stage-3 test access; the others cannot be checked |

## E. Items in the report that are not code claims

Section 8 (limitations, division of labour), the acknowledgments, and RQ5 (SWE-bench Lite generalization;
described as future work) contain no code claims. No SWE-bench code exists in this package, consistent with the report.
