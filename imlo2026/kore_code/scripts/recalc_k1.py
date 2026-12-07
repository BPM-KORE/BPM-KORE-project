#!/usr/bin/env python3
"""KORE v5 단계 1 독립 재계산(검증용). score_k1.py와 무관하게 따로 쓴 채점 코드.
사용법: python3 recalc_k1.py <result.json> <출력.json> [정답.json] [사람판 배정.json]
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GOLD_DEFAULT = os.path.join(HERE, "..", "secret", "koblex_rebuilt.json")
HUM_DEFAULT = os.path.join(HERE, "..", "secret", "koblex_human60.json")
N_BOOT, SEED, MARGIN = 5000, 20261120, -0.03
METRICS = ("r10", "r3", "any3", "all10", "mrr", "r20", "r100")


def main():
    res = json.load(open(sys.argv[1], encoding="utf-8"))
    out_path = sys.argv[2]
    gold_rows = json.load(open(sys.argv[3] if len(sys.argv) > 3 else GOLD_DEFAULT, encoding="utf-8"))
    gold = {g["kid"]: [int(x) for x in g["gold_uid"]] for g in gold_rows}
    hum_path = sys.argv[4] if len(sys.argv) > 4 else HUM_DEFAULT
    hid2kid = {}
    if os.path.isfile(hum_path):
        hid2kid = {h["hid"]: h["kid"] for h in json.load(open(hum_path, encoding="utf-8"))}
    K, POOL = res["meta"]["rrf_k"], res["meta"]["pool"]
    notes = {"missing_scores": {}, "missing_gold_qids": {}}

    def kid_of(qid):
        if qid in gold:
            return qid
        return hid2kid.get(qid)

    def rrf(lists):
        sc = {}
        for l in lists:
            for rank, d in enumerate(l, 1):
                sc[d] = sc.get(d, 0.0) + 1.0 / (K + rank)
        return sorted(sc, key=lambda d: (-sc[d], d))

    def rerank(table, s, qid, cands):
        """점수 높은 순, 동점은 후보 목록에서 앞선 것."""
        sc = res.get(table, {}).get(s, {}).get(qid)
        if sc is None or cands is None:
            return None
        miss = sum(1 for d in cands if str(d) not in sc)
        if miss:   # 점수가 하나라도 없으면 그 질문에서 이 구성은 만들지 않는다(없는 점수로 줄 세우지 않는다)
            key = f"{table}/{s}"
            notes["missing_scores"][key] = notes["missing_scores"].get(key, 0) + miss
            return None
        pos = {d: i for i, d in enumerate(cands)}
        return sorted(cands, key=lambda d: (-sc.get(str(d), float("-inf")), pos[d]))

    def build(s, qid):
        """구성 이름 -> (최종 순위 목록, 후보 20개 또는 None). 재료가 없으면 그 구성은 뺀다."""
        r = res["rank"][s][qid]
        g = lambda *ks: [r[k] for k in ks] if all(k in r for k in ks) else None
        top = lambda ls: rrf(ls)[:POOL] if ls else None
        c = {}

        def put(name, final, pool=None):
            if final is not None:
                c[name] = (final, pool)

        def fuse(*ls):
            return rrf(list(ls)) if all(l is not None for l in ls) else None

        # 검색기 하나
        if "q:bm25" in r: put("기본 RAG (BM25)", r["q:bm25"])
        if "q:dense" in r: put("dense (bge-m3)", r["q:dense"])
        if "q:qemb" in r: put("Qwen3 임베딩 4B", r["q:qemb"])
        if "q:qemb8" in r: put("Qwen3 임베딩 8B", r["q:qemb8"])
        # 후보 묶음(모두 상위 20)
        dense20 = r["q:dense"][:POOL] if "q:dense" in r else None
        hybrid = top(g("q:dense", "q:bm25"))
        hyde = top(g("q:dense", "hyde:dense"))
        mqk = [k for n in (1, 2, 3) for k in (f"mq{n}:dense", f"mq{n}:bm25") if k in r]
        ragf = top(g("q:dense", "q:bm25", *mqk)) if mqk else None
        triple = top(g("q:dense", "q:bm25", "q:qemb"))
        triple8 = top(g("q:dense", "q:bm25", "q:qemb8"))
        cand3 = top(g("q:dense", "rwg:dense", "rwg:bm25"))
        cand4 = top(g("q:dense", "rwg:dense", "rwg:bm25", "q:qemb", "rwg:qemb"))
        cand4s = top(g("q:dense", "rwg:dense", "rwg:bm25", "q:qemb06", "rwg:qemb06"))
        # 표준 기준선
        put("[표준] dense→bge재순위", rerank("ce", s, qid, dense20), dense20)
        put("[표준] 하이브리드→bge재순위", rerank("ce", s, qid, hybrid), hybrid)
        put("[HyDE]", hyde, hyde)
        put("[HyDE]→bge재순위", rerank("ce", s, qid, hyde), hyde)
        put("[RAG-Fusion]", ragf, ragf)
        put("[RAG-Fusion]→bge재순위", rerank("ce", s, qid, ragf), ragf)
        # 센 모델·센 조합
        for nm, key, tab in (("[센 모델] Qwen3 4B 두 모델", "q:qemb", "qrr"),
                             ("[센 모델 8B] Qwen3 8B 두 모델", "q:qemb8", "qrr8"),
                             ("[작은 모델] Qwen3 0.6B 두 모델", "q:qemb06", "qrr06")):
            p = r[key][:POOL] if key in r else None
            put(nm, rerank(tab, s, qid, p), p)
        put("[센 조합] 하이브리드→Qwen3재순위", rerank("qrr", s, qid, hybrid), hybrid)
        put("[센 조합] 세 검색기→Qwen3재순위", rerank("qrr", s, qid, triple), triple)
        put("[센 조합 8B] 세 검색기→Qwen3 8B 재순위", rerank("qrr8", s, qid, triple8), triple8)
        put("[센 조합] 세 검색기→재순위 2개 합치기",
            fuse(triple, rerank("ce", s, qid, triple), rerank("qrr", s, qid, triple)), triple)
        # KORE
        v2 = rerank("judge", s, qid, cand3)
        put("KORE v2", v2, cand3)
        put("KORE v3", fuse(cand3, v2), cand3)
        put("KORE v3.5", fuse(cand3, v2, rerank("ce", s, qid, dense20)), cand3)
        j4, c4, q4 = rerank("judge", s, qid, cand4), rerank("ce", s, qid, cand4), rerank("qrr", s, qid, cand4)
        put("KORE v4", fuse(cand4, j4, c4, q4), cand4)
        put("KORE v4-Lite", q4, cand4)
        put("KORE v4-Lite 작은 판", rerank("qrr06", s, qid, cand4s), cand4s)
        put("분해: v4 후보만", cand4, cand4)
        put("분해: v4에서 LLM 채점 빼기", fuse(cand4, c4, q4), cand4)
        put("분해: v4 후보 → Qwen3 4B 재순위만", q4, cand4)
        return c

    def score(lst, gs):
        gset = set(gs); n = len(gset)
        hit = lambda k: len(gset & set(lst[:k]))
        first = next((i for i, d in enumerate(lst[:10], 1) if d in gset), None)
        return {"r10": hit(10) / n, "r3": hit(3) / n, "any3": float(hit(3) > 0), "all10": float(hit(10) == n),
                "mrr": 1.0 / first if first else 0.0, "r20": hit(20) / n, "r100": hit(100) / n}

    # ---------------- 질문별 채점 ----------------
    per = {}      # per[s][구성][kid] = 지표
    built = {}    # built[s][qid] = 구성 dict
    qkid = {}     # qkid[s] = [(qid, kid)]
    for s in res["rank"]:
        per[s], built[s], qkid[s] = {}, {}, []
        for qid in res["rank"][s]:
            kid = kid_of(qid)
            if kid is None:
                notes["missing_gold_qids"].setdefault(s, []).append(qid); continue
            qkid[s].append((qid, kid))
            built[s][qid] = build(s, qid)
            for name, (final, _) in built[s][qid].items():
                per[s].setdefault(name, {})[kid] = score(final, gold[kid])
    nq = {s: len(qkid[s]) for s in per}
    # 모든 질문에 다 있는 구성만 평균을 낸다(일부만 있으면 따로 적는다)
    means, partial = {}, {}
    for s in per:
        means[s] = {}
        for name, d in per[s].items():
            if len(d) != nq[s]:
                partial.setdefault(s, {})[name] = len(d); continue
            means[s][name] = {m: float(np.mean([d[k][m] for _, k in qkid[s]])) for m in METRICS}

    rng = np.random.default_rng(SEED)

    def diff(sa, a, sb, b, metric="r10"):
        """짝지은 차이 a−b. 두 묶음에 모두 있는 kid로 짝짓는다."""
        if a not in means.get(sa, {}) or b not in means.get(sb, {}):
            return None
        ks = sorted(set(per[sa][a]) & set(per[sb][b]))
        d = np.array([per[sa][a][k][metric] - per[sb][b][k][metric] for k in ks])
        idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
        bm = d[idx].mean(1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return {"a": f"{sa}:{a}", "b": f"{sb}:{b}", "metric": metric, "n": len(d), "diff": float(d.mean()),
                "ci_lo": float(lo), "ci_hi": float(hi),
                "higher_same_lower": [int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())]}

    def best(s, pred):
        cs = [n for n in means[s] if pred(n)]          # 정의 순서를 지킨다(완전 동률이면 먼저 정의된 것)
        if not cs:
            return None
        return max(cs, key=lambda n: (means[s][n]["r10"], means[s][n]["mrr"]))

    is_br = lambda n: n.startswith("[")
    is_kore = lambda n: n.startswith("KORE") or n.startswith("분해")
    lay_sets = [s for s in per if not s.endswith("exp")]
    exp_sets = [s for s in per if s.endswith("exp")]
    BASE, V4, LITE, LITES = "기본 RAG (BM25)", "KORE v4", "KORE v4-Lite", "KORE v4-Lite 작은 판"

    def verdict3(d):
        if d is None: return None
        return "이김" if d["ci_lo"] > 0 else ("짐" if d["ci_hi"] < 0 else "구분 못 함")

    def noninf(d):
        if d is None: return None
        return "비열등" if d["ci_lo"] > MARGIN else "비열등 아님"

    out = {"meta": {k: res["meta"].get(k) for k in ("rrf_k", "pool", "depth", "fake", "n_queries", "sets_sig")},
           "n_scored": nq, "means": means, "partial_configs": partial, "strongest": {}, "diffs": {}, "q4": {},
           "bench": res.get("bench", {}), "notes": notes,
           "verdict_note": "판정 글자(이김/짐/비열등)는 사전 지정 문서를 못 읽고 추정한 규칙이다. 점추정과 구간만 믿을 것."}

    for s in lay_sets:
        strong = best(s, is_br)
        out["strongest"][s] = strong
        D = {}
        for m in ("r10", "r3", "mrr"):
            D[f"v4 − 가장 센 상대 ({m})"] = diff(s, V4, s, strong, m) if strong else None
        D["v4-Lite − v4"] = diff(s, LITE, s, V4)
        D["v4-Lite 작은 판 − v4"] = diff(s, LITES, s, V4)
        D["[질문 3] v4 − v4-Lite"] = diff(s, V4, s, LITE)
        D["v4 − 상대별"] = {n: diff(s, V4, s, n) for n in means[s] if n != V4}
        if D["v4 − 가장 센 상대 (r10)"]: D["v4 − 가장 센 상대 (r10)"]["verdict_guess"] = verdict3(D["v4 − 가장 센 상대 (r10)"])
        for k in ("v4-Lite − v4", "v4-Lite 작은 판 − v4"):
            if D[k]: D[k]["verdict_guess"] = noninf(D[k])
        # 질문 1: 격차. '가장 센'의 범위를 세 가지로 모두 낸다.
        for e in exp_sets:
            gap = {}
            for label, pred in (("KORE 제외 전부(주 해석)", lambda n: not is_kore(n)), ("전체", lambda n: True),
                                ("[ ]로 시작하는 구성만", is_br)):
                bl, be = best(s, pred), best(e, pred)
                gap[label] = {"lay_best": bl, "exp_best": be,
                              "lay_best_r10": means[s][bl]["r10"] if bl else None,
                              "exp_best_r10": means[e][be]["r10"] if be else None,
                              "일반인 가장 센 − 전문가 가장 센": diff(s, bl, e, be) if bl and be else None}
            gap["전문가 기본 − 일반인 기본"] = diff(e, BASE, s, BASE)
            # 격차 메운 비율 = (구성의 일반인 r10 − 일반인 기본) / (전문가 X − 일반인 기본). 분모 X 두 가지.
            lb = means[s][BASE]["r10"]
            eb = means[e][BASE]["r10"]
            ebest = best(e, lambda n: not is_kore(n)); es = means[e][ebest]["r10"]
            cl = {}
            for n in means[s]:
                v = means[s][n]["r10"] - lb
                cl[n] = {"분모=전문가 기본−일반인 기본": v / (eb - lb) if eb != lb else None,
                         "분모=전문가 가장 센−일반인 기본": v / (es - lb) if es != lb else None}
            gap["격차 메운 비율"] = cl
            gap["분모 값"] = {"전문가 기본−일반인 기본": eb - lb, "전문가 가장 센−일반인 기본": es - lb, "전문가 가장 센": ebest}
            D[f"[질문 1] 격차 ({s} 대 {e})"] = gap
        out["diffs"][s] = D
        # 질문 4: 병목. 상위 3에 정답이 못 든 질문에서 정답이 후보 20개 안에 있었는가.
        q4 = {}
        for name in [n for n in (strong, V4, LITE) if n and n in means[s]]:
            A = dict(n=0, in_pool=0, not_pool_in_100=0, nowhere=0)   # 뜻 가: 상위 3에 정답이 하나도 없다
            B = dict(n=0, in_pool=0, not_pool_in_100=0, nowhere=0)   # 뜻 나: 상위 3에 정답이 다 들지 못했다
            for qid, kid in qkid[s]:
                final, pool = built[s][qid][name]
                gs = set(gold[kid]); top3 = set(final[:3]); pl = set(pool or final[:POOL])
                any100 = set().union(*[set(v) for v in res["rank"][s][qid].values()])
                for T, missing in ((A, gs if not (gs & top3) else set()), (B, gs - top3)):
                    if not missing: continue
                    T["n"] += 1
                    if missing & pl: T["in_pool"] += 1                 # 후보에는 있었다 → 줄 세우기 문제
                    elif missing & any100: T["not_pool_in_100"] += 1   # 어느 검색기 상위 100에는 있었다 → 후보 합치기 문제
                    else: T["nowhere"] += 1                            # 아무 검색기도 못 찾았다 → 검색 문제
            q4[name] = {"상위3에 정답 하나도 없음": A, "상위3에 정답이 다 들지 못함": B}
        out["q4"][s] = q4

    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # 화면 요약
    for s in means:
        print(f"== {s} (n={nq[s]})  " + " ".join(METRICS))
        for n, v in sorted(means[s].items(), key=lambda x: -x[1]["r10"]):
            print(f"  {n:<34} " + " ".join(f"{v[m]:.4f}" for m in METRICS))
    f = lambda d: "없음" if d is None else f"{d['diff']:+.4f} [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}] n={d['n']} {d['higher_same_lower']}"
    for s in lay_sets:
        D = out["diffs"][s]
        print(f"== {s} 가장 센 상대 = {out['strongest'][s]}")
        for k, d in D.items():
            if k.startswith("[질문 1]"):
                for lab, g in d.items():
                    if isinstance(g, dict) and "lay_best" in g:
                        print(f"  {k} {lab}: 일반인 {g['lay_best']} {g['lay_best_r10']:.4f} / 전문가 {g['exp_best']} {g['exp_best_r10']:.4f} / 차이 {f(g['일반인 가장 센 − 전문가 가장 센'])}")
                print("  격차 메운 비율 KORE v4:", d["격차 메운 비율"].get(V4), d["분모 값"])
            elif k != "v4 − 상대별":
                print(f"  {k}: {f(d)}")
        for n, t in out["q4"][s].items():
            print(f"  [질문 4] {n}: {t}")
    print("notes", notes, "partial", partial)


if __name__ == "__main__":
    main()
