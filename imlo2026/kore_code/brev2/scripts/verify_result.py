"""받은 결과가 온전한지 검사한다(정답 없이). 사용: python3 verify_result.py <결과 폴더>
이 검사가 PASS여야 실행이 끝난 것이다. 성능 채점은 여기서 하지 않는다(정답이 이 컴퓨터에 없다)."""
import sys, os, json
d = sys.argv[1]; bad, warn = [], []
def load(n):
    p = os.path.join(d, n)
    if not os.path.isfile(p):
        bad.append(f"{n} 없음"); return None
    return json.load(open(p, encoding="utf-8"))
R = load("result.json")
if R:
    for k in ("A_bm25", "B_bge", "C_rewrite", "D_qwen_embed4b", "E_bge_rerank", "F_qwen_rerank4b", "G_llm_judge", "I_lite06", "H_qwen8b"):
        st = R["status"].get(k, "없음")
        if not st.startswith("ok"):
            bad.append(f"단계 1b {k}: {st[:90]}")
    L = R["rank"].get("klay", {}); n = len(L)
    same = sum(1 for r in L.values() if r.get("rwg:qemb") == r.get("q:qemb"))
    miss = sum(1 for r in L.values() if "rwg:qemb" not in r or "rwg:qemb06" not in r)
    if miss: bad.append(f"재작성 임베딩 순위가 없는 문항 {miss}/{n}")
    if same > n * 0.2: bad.append(f"재작성 임베딩이 원 질문과 똑같은 문항 {same}/{n} (구멍이 안 메워짐)")
    for key, need in (("qrr", 20), ("judge", 20), ("qrr06", 20)):
        got = R.get(key, {}).get("klay", {}); few = sum(1 for q in L if len(got.get(q, {})) < need)
        if few: bad.append(f"{key}: 점수가 {need}개보다 적은 문항 {few}/{n}")
    jd, ce = R.get("judge", {}).get("klay", {}), R.get("ce", {}).get("klay", {})
    few = sum(1 for q in L if any(k not in ce.get(q, {}) for k in jd.get(q, {})) or not jd.get(q))
    if few: bad.append(f"ce: KORE 후보에 bge 재순위 점수가 빠진 문항 {few}/{n}")
    k = len(R.get("qrr", {}).get("kexp", {}))
    if k < len(R["rank"].get("kexp", {})): bad.append(f"qrr 전문가 질문 {k}문항뿐")
    if not R["meta"].get("repair_1b"): warn.append("repair_1b 표시가 없다(보충 job이 아닌 옛 job이 돌았을 수 있다)")
    RRF_K, POOL = R["meta"].get("rrf_k", 60), R["meta"].get("pool", 20)
    def rrf20(ls):
        sc = {}
        for l in ls:
            for r_, dd in enumerate(l, 1):
                sc[dd] = sc.get(dd, 0.0) + 1.0 / (RRF_K + r_)
        return sorted(sc, key=lambda x: (-sc[x], x))[:POOL]
    def cand34(r):
        if not all(k in r for k in ("q:dense", "rwg:dense", "rwg:bm25", "q:qemb", "rwg:qemb")):
            return None
        return list(dict.fromkeys(rrf20([r["q:dense"], r["rwg:dense"], r["rwg:bm25"]]) +
                                  rrf20([r["q:dense"], r["rwg:dense"], r["rwg:bm25"], r["q:qemb"], r["rwg:qemb"]])))
    for key in ("judge", "qrr", "ce"):
        got = R.get(key, {}).get("klay", {})
        m = sum(1 for q, r in L.items() if cand34(r) is None or any(str(x) not in got.get(q, {}) for x in cand34(r)))
        if m: bad.append(f"{key}: cand3·cand4 후보 중 점수가 빠진 문항 {m}/{n}")
K = load("result_k2.json")
if K:
    for k in ("S1_embed_base", "S2_gen_sub_rewrite", "S3_embed_gen", "S4_rr8_base", "S5_gen_hop2", "S6_expand", "S7_rr8_rest", "S8_rr06", "S9_rr8_taskB"):
        st = K["status"].get(k, "없음")
        (warn if k == "S9_rr8_taskB" and st.startswith("skip") else bad).append(f"단계 2 {k}: {st[:90]}") if not st.startswith("ok") else None
    S = K["src"].get("dlay", {}); n = len(S)
    if n != K["meta"]["n_queries"].get("dlay"): bad.append(f"단계 2 질문 {n}개뿐")
    for name in ("q", "qB", "nbr", "follow"):
        m = sum(1 for r in S.values() if name not in r)
        if m: bad.append(f"단계 2 후보 길 '{name}'이 없는 문항 {m}/{n}")
    nosub = sum(1 for r in S.values() if "sub1" not in r)
    if nosub > n * 0.1: bad.append(f"나눠 묻기 질의가 없는 문항 {nosub}/{n}")
    few = sum(1 for q in S if len(K.get("rr8", {}).get("dlay", {}).get(q, {})) < 100)
    if few: bad.append(f"8B 재순위 점수가 100개보다 적은 문항 {few}/{n}")
    TAKE = K["meta"].get("take", {})
    def k2_union(r):
        out = []
        for name, ids in r.items():
            kind = "sub" if name.startswith("sub") else name
            for i in ids[:TAKE.get(kind, len(ids))]:
                if i not in out: out.append(i)
        return out
    for name in ("rw", "hop2"):
        m = sum(1 for r in S.values() if name not in r)
        if m > n * 0.1: bad.append(f"단계 2 후보 길 '{name}'이 없는 문항 {m}/{n}")
    for name in ("nbr", "follow"):
        m = sum(1 for r in S.values() if not r.get(name))
        if m > n * 0.05: bad.append(f"단계 2 후보 길 '{name}'이 비어 있는 문항 {m}/{n}")
    for key in ("rr8", "rr06"):
        sc = K.get(key, {}).get("dlay", {})
        m = sum(1 for q, r in S.items() if any(str(i) not in sc.get(q, {}) for i in k2_union(r)))
        if m: bad.append(f"단계 2 {key}: 모은 후보 중 점수가 빠진 문항 {m}/{n}")
    for key in ("rr8", "rr06"):
        got = K.get(key, {}).get("dexp", {}); few2 = sum(1 for q in K["src"].get("dexp", {}) if len(got.get(q, {})) < 20)
        if few2 or not got: bad.append(f"단계 2 {key} dexp: 점수가 20개보다 적은 문항 {few2}")
    if K["status"].get("S9_rr8_taskB", "").startswith("ok"):
        got = K.get("rr8B", {}).get("dlay", {}); few2 = sum(1 for q in S if len(got.get(q, {})) < 100)
        if few2: bad.append(f"단계 2 rr8B: 점수가 100개보다 적은 문항 {few2}/{n}")
    print("단계 2: 질문당 모은 후보 평균", K["meta"].get("union_size_mean"), "| 걸린 초", K["meta"].get("seconds_total"))
for w in warn: print("주의:", w)
for b in bad: print("실패:", b)
print("PASS" if not bad else f"FAIL ({len(bad)}개)")
sys.exit(0 if not bad else 1)
