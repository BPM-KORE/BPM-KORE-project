"""진짜 result.json이 오면 먼저 돌릴 점검. 사용: python3 check_result.py <result.json> [run.log]
계산은 바꾸지 않고, 조용히 틀어질 수 있는 곳만 센다."""
import sys, json, collections, re
R = json.load(open(sys.argv[1], encoding="utf-8"))
M = R["meta"]
print("1) 단계 상태:", R["status"])
bad = {k: v for k, v in R["status"].items() if not v.startswith("ok")}
print("   실패 단계:", bad or "없음")
print("2) dtype:", M.get("dtype"), "| gpu:", M.get("gpu"), "| fake:", M.get("fake"), "| run_8b:", M.get("run_8b"))
for k in ("qrr_yes_no", "qrr8_yes_no", "qrr06_yes_no"):
    v = M.get(k); print(f"   {k}: {v}", "(정상 [9693, 2152])" if v == [9693, 2152] else "<- 확인 필요" if v else "(기록 없음: 그 단계가 안 돌았거나 앞에서 실패)")
rank = R["rank"]
def cnt(s, f):
    return sum(1 for q, r in rank.get(s, {}).items() if f(q, r))
for s in rank:
    n = len(rank[s])
    print(f"3) [{s}] 문항 {n}")
    print("   BM25가 빈 질문이라 0..99를 돌려준 문항:", cnt(s, lambda q, r: r.get("q:bm25") == list(range(100))))
    for a, b in (("rwg:dense", "q:dense"), ("rwg:bm25", "q:bm25"), ("rwg:qemb", "q:qemb"), ("rwg:qemb06", "q:qemb06"), ("hyde:dense", "q:dense")):
        if any(a in r for r in rank[s].values()):
            same = cnt(s, lambda q, r: a in r and b in r and r[a][:20] == r[b][:20])
            print(f"   {a} 상위20이 {b} 상위20과 똑같은 문항: {same}  (다시 쓰기가 비어 원 질문을 쓴 경우)")
    keys = collections.Counter(k for r in rank[s].values() for k in r)
    short = {k: v for k, v in keys.items() if v != n}
    print("   일부 문항에만 있는 순위 키:", short or "없음")
rw = R.get("rewrite", {})
for s in rw:
    e = collections.Counter()
    for q, d in rw[s].items():
        for k in ("ground", "hyde", "multi"):
            if not (d.get(k) or "").strip():
                e[k] += 1
        lines = [ln for ln in (d.get("multi") or "").split("\n") if len(re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip()) >= 5]
        if len(lines) < 3:
            e["multi 3줄 미만(원 질문으로 채움)"] += 1
    print(f"4) [{s}] 다시 쓰기 빈 것/모자란 것:", dict(e) or "없음", f"(문항 {len(rw[s])})")
for key in ("qrr", "qrr8", "qrr06", "ce", "judge"):
    for s, d in R.get(key, {}).items():
        vals = [v for q in d.values() for v in q.values()]
        if not vals:
            continue
        top_tie = 0
        for q, sc in d.items():
            v = sorted(sc.values(), reverse=True)
            if len(v) >= 2 and v[0] == v[1]:
                top_tie += 1
        msg = ""
        if key.startswith("qrr"):
            msg = f" 1.0으로 반올림된 점수 {sum(1 for v in vals if v >= 1.0)}개, 0.0 {sum(1 for v in vals if v <= 0.0)}개"
        print(f"5) {key}[{s}] 점수 {len(vals)}개, 문항 {len(d)},{msg}, 1등 점수가 같은 문항 {top_tie}")
B = R.get("bench", {})
need = ["bm25_search", "embed_search_bge", "embed_search_qemb06", "embed_search_qemb4", "embed_search_qemb8", "gen_rewrite", "gen_hyde",
        "gen_multi", "judge_20docs", "ce_20docs", "qrr06_20docs", "qrr4_20docs", "qrr8_20docs"]
print("6) 속도 기록 빠진 것:", [k for k in need if k not in B] or "없음", "| bench_note:", M.get("bench_note", "없음(J가 끝까지 못 감)"))
for k, v in B.items():
    print(f"   {k:22s} {v}")
if len(sys.argv) > 2:
    log = open(sys.argv[2], encoding="utf-8", errors="replace").read()
    for pat in ("OutOfMemoryError", "out of memory", "메모리 부족", "Traceback", "fail ", "경고"):
        print(f"7) run.log '{pat}' {log.count(pat)}회")
