"""KORE v5 단계 1(KoBLEX) 채점. 사용: python3 score_k1.py <result.json>
구성과 지표는 사전 지정(claude/KORE_v5_단계1_사전지정_2026-11-19.md)과 같다. 결과를 보고 바꾸지 않는다.
2026-11-20 고친 것(계산은 그대로): 세션 파일이 사라져서 정답 대응표를 secret/koblex_rebuilt.json(공개 자료에서 다시 만든 것)으로
읽는다. 사람판(khum, H01~H60)의 정답은 secret/koblex_human60.json으로 잇는다. 말투 표는 secret/koblex_style.json이 있을 때만 쓴다."""
import sys, os, json, random, hashlib, collections

W = os.environ.get("KORE_WORK", "work")
RES = json.load(open(sys.argv[1], encoding="utf-8"))
rows = [json.loads(l) for l in open(os.path.join(os.environ.get("KORE_KOBLEX_SRC", "KoBLEX/experiments/source"), "statute.jsonl"), encoding="utf-8") if l.strip()]
DOCS = list(dict.fromkeys(r["hierarchy"] + r["content"] for r in rows))
assert RES["meta"]["n_docs"] == len(DOCS), (RES["meta"]["n_docs"], len(DOCS))
assert RES["meta"]["doc_sha256"] == hashlib.sha256("\n".join(DOCS).encode("utf-8")).hexdigest(), "문서 순서가 다르다"
F = json.load(open(f"{W}/secret/koblex_rebuilt.json", encoding="utf-8"))
GOLD = {f["kid"]: sorted(set(f["gold_uid"])) for f in F}
HOPS = {f["kid"]: len(set(f["gold_uid"])) for f in F}
STYLE = {f["kid"]: "미상" for f in F}
if os.path.isfile(f"{W}/secret/koblex_style.json"):
    STYLE.update(json.load(open(f"{W}/secret/koblex_style.json", encoding="utf-8")))
if os.path.isfile(f"{W}/secret/koblex_human60.json"):
    for h in json.load(open(f"{W}/secret/koblex_human60.json", encoding="utf-8")):
        GOLD[h["hid"]] = GOLD[h["kid"]]; HOPS[h["hid"]] = HOPS[h["kid"]]; STYLE[h["hid"]] = "사람:" + h["writer"]
K, POOL = RES["meta"]["rrf_k"], RES["meta"]["pool"]


def rrf(ls):
    sc = {}
    for l in ls:
        for r, d in enumerate(l, 1):
            sc[d] = sc.get(d, 0) + 1 / (K + r)
    return sorted(sc, key=lambda d: (-sc[d], d))


def by(score, cands):
    pos = {d: n for n, d in enumerate(cands)}
    return sorted(cands, key=lambda d: (-score[str(d)], pos[d]))


def has(sc, c):
    return bool(sc) and all(str(i) in sc for i in c)


def systems(s, q):
    r = RES["rank"][s][q]
    g = lambda k: RES.get(k, {}).get(s, {}).get(q, {})
    ce, qrr, qrr8, qrr06, jd = g("ce"), g("qrr"), g("qrr8"), g("qrr06"), g("judge")
    out = {"기본 RAG (BM25)": r["q:bm25"]}
    if "q:dense" in r:
        out["dense (bge-m3)"] = r["q:dense"]
    if "q:qemb" in r:
        out["Qwen3 임베딩 4B"] = r["q:qemb"]
        q20 = r["q:qemb"][:POOL]
        if has(qrr, q20):
            out["[센 모델] Qwen3 4B 두 모델"] = by(qrr, q20)
    if "q:qemb8" in r:
        out["Qwen3 임베딩 8B"] = r["q:qemb8"]
        q8 = r["q:qemb8"][:POOL]
        if has(qrr8, q8):
            out["[센 모델 8B] Qwen3 8B 두 모델"] = by(qrr8, q8)
    if "q:qemb06" in r:
        q06 = r["q:qemb06"][:POOL]
        if has(qrr06, q06):
            out["[작은 모델] Qwen3 0.6B 두 모델"] = by(qrr06, q06)
    if s.endswith("exp") or "q:dense" not in r:
        return out
    dense20 = r["q:dense"][:POOL]
    hybrid = rrf([r["q:dense"], r["q:bm25"]])[:POOL]
    if has(ce, dense20):
        out["[표준] dense→bge재순위"] = by(ce, dense20)
    if has(ce, hybrid):
        out["[표준] 하이브리드→bge재순위"] = by(ce, hybrid)
    if "hyde:dense" in r:
        hf = rrf([r["q:dense"], r["hyde:dense"]])[:POOL]
        out["[HyDE]"] = hf
        if has(ce, hf):
            out["[HyDE]→bge재순위"] = by(ce, hf)
    mq = [r[k] for n in (1, 2, 3) for k in (f"mq{n}:dense", f"mq{n}:bm25") if k in r]
    if mq:
        rf = rrf([r["q:dense"], r["q:bm25"]] + mq)[:POOL]
        out["[RAG-Fusion]"] = rf
        if has(ce, rf):
            out["[RAG-Fusion]→bge재순위"] = by(ce, rf)
    if has(qrr, hybrid):
        out["[센 조합] 하이브리드→Qwen3재순위"] = by(qrr, hybrid)
    if "q:qemb" in r:
        tri = rrf([r["q:dense"], r["q:bm25"], r["q:qemb"]])[:POOL]
        if has(qrr, tri):
            out["[센 조합] 세 검색기→Qwen3재순위"] = by(qrr, tri)
            if has(ce, tri):
                out["[센 조합] 세 검색기→재순위 2개 합치기"] = rrf([tri, by(ce, tri), by(qrr, tri)])
    if "q:qemb8" in r:
        tri8 = rrf([r["q:dense"], r["q:bm25"], r["q:qemb8"]])[:POOL]
        if has(qrr8, tri8):
            out["[센 조합 8B] 세 검색기→Qwen3 8B 재순위"] = by(qrr8, tri8)
    if "rwg:dense" in r:
        c3 = rrf([r["q:dense"], r["rwg:dense"], r["rwg:bm25"]])[:POOL]
        if has(jd, c3):
            v2 = by(jd, c3)
            out["KORE v2"] = v2
            out["KORE v3"] = rrf([c3, v2])
            if has(ce, dense20):
                out["KORE v3.5"] = rrf([c3, v2, by(ce, dense20)])
        if "q:qemb" in r and "rwg:qemb" in r:
            c4 = rrf([r["q:dense"], r["rwg:dense"], r["rwg:bm25"], r["q:qemb"], r["rwg:qemb"]])[:POOL]
            sig = [c4] + [by(sc, c4) for sc in (jd, ce, qrr) if has(sc, c4)]
            out["KORE v4"] = rrf(sig)
            out["_v4_signals"] = len(sig)
            if has(ce, c4) and has(qrr, c4):
                out["분해: v4에서 LLM 채점 빼기"] = rrf([c4, by(ce, c4), by(qrr, c4)])
            if has(qrr, c4):
                out["분해: v4 후보 → Qwen3 4B 재순위만"] = by(qrr, c4)
                out["KORE v4-Lite"] = by(qrr, c4)
            out["분해: v4 후보만"] = c4
        if "q:qemb06" in r and "rwg:qemb06" in r:
            c406 = rrf([r["q:dense"], r["rwg:dense"], r["rwg:bm25"], r["q:qemb06"], r["rwg:qemb06"]])[:POOL]
            if has(qrr06, c406):
                out["KORE v4-Lite 작은 판"] = by(qrr06, c406)
    return out


def metrics(rank, gold):
    g = set(gold)
    first = next((n for n, d in enumerate(rank[:10], 1) if d in g), None)
    return {"r10": len(g & set(rank[:10])) / len(g), "r3": len(g & set(rank[:3])) / len(g),
            "any3": float(bool(g & set(rank[:3]))), "all10": float(g <= set(rank[:10])),
            "mrr": 1 / first if first else 0.0, "r20": len(g & set(rank[:20])) / len(g),
            "r100": len(g & set(rank[:100])) / len(g)}


SIGNALS = collections.Counter()


def table(s):
    qs = sorted(RES["rank"].get(s, {}))
    per = collections.defaultdict(dict)
    for q in qs:
        for name, rk in systems(s, q).items():
            if name == "_v4_signals":
                SIGNALS[(s, rk)] += 1
            elif not name.startswith("_"):
                per[name][q] = metrics(rk, GOLD[q])
    # 모든 질문에서 계산된 구성만 남긴다(빠진 질문이 있으면 짝지은 비교가 틀어진다)
    for name in list(per):
        if len(per[name]) != len(qs):
            print(f"  경고: [{s}] {name} 은(는) {len(per[name])}/{len(qs)}문항만 계산됨 → 표에서 뺌")
            del per[name]
    return qs, per


def mean(d, m, qs=None):
    qs = qs if qs is not None else list(d)
    return sum(d[q][m] for q in qs) / len(qs) if qs else float("nan")


def boot(a, b, qs, m="r10", n=5000):
    rng = random.Random(0)
    diffs = [a[q][m] - b[q][m] for q in qs]
    base = sum(diffs) / len(diffs)
    bs = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(n))
    hi = sum(1 for x in diffs if x > 0); lo = sum(1 for x in diffs if x < 0)
    return base, bs[int(0.025 * n)], bs[int(0.975 * n) - 1], hi, len(diffs) - hi - lo, lo


def verdict(lo, hi):
    return "이김" if lo > 0 else ("짐" if hi < 0 else "판단 불가")


def show(s):
    qs, per = table(s)
    if not qs:
        return qs, per
    print(f"\n== {s} ({len(qs)}문항)  상위10 정답비율 / 상위3 정답비율 / 상위3 하나라도 / 상위10 모두 / MRR / 상위20 / 상위100")
    for name in sorted(per, key=lambda n: -mean(per[n], "r10")):
        d = per[name]
        print(f"  {name:36s} {mean(d,'r10'):.3f} {mean(d,'r3'):.3f} {mean(d,'any3'):.3f} {mean(d,'all10'):.3f} "
              f"{mean(d,'mrr'):.3f} {mean(d,'r20'):.3f} {mean(d,'r100'):.3f}")
    return qs, per


qe, pe = show("kexp")
ql, pl = show("klay")
qh, ph = show("khum")
print("\nv4에 들어간 신호 수(4여야 한다):", dict(SIGNALS))

def report(qs, per, label, exp=None):
    if "KORE v4" not in per:
        print(f"\n[{label}] KORE v4 없음"); return
    opp = [n for n in per if n.startswith("[")]
    best = max(opp, key=lambda n: (mean(per[n], "r10"), mean(per[n], "mrr")))
    print(f"\n== [{label}] 주 비교(상위 10 정답 비율). 가장 센 상대 = {best}")
    d, lo, hi, a, b, c = boot(per["KORE v4"], per[best], qs)
    print(f"  KORE v4 − 가장 센 상대  {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  높/같/낮 {a}/{b}/{c} → {verdict(lo, hi)}")
    for n in sorted(opp, key=lambda n: -mean(per[n], "r10")) + [x for x in per if x.startswith("분해") or x.startswith("KORE v") and x != "KORE v4"]:
        d, lo, hi, a, b, c = boot(per["KORE v4"], per[n], qs)
        print(f"  KORE v4 − {n:34s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  {a}/{b}/{c}")
    d, lo, hi, *_ = boot(per["KORE v4"], per[best], qs, m="r3"); print(f"  주 비교를 상위 3 정답 비율로: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    d, lo, hi, *_ = boot(per["KORE v4"], per[best], qs, m="mrr"); print(f"  주 비교를 MRR로: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    # 질문 3
    if "분해: v4 후보 → Qwen3 4B 재순위만" in per:
        d, lo, hi, a, b, c = boot(per["KORE v4"], per["분해: v4 후보 → Qwen3 4B 재순위만"], qs)
        print(f"  [질문 3] v4 − v4 후보→Qwen3 4B 재순위만 {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    # 질문 4: 병목
    for n in (best, "KORE v4"):
        miss = [q for q in qs if per[n][q]["r3"] < 1]
        inpool = [q for q in miss if per[n][q]["r20"] > per[n][q]["r3"]]
        print(f"  [질문 4] {n}: 상위3에 정답이 다 들지 못한 {len(miss)}문항 중 후보 20개 안에 빠진 정답이 있던 문항 {len(inpool)}")
    # 말투별, 정답 수별
    for key, grp in (("말투", STYLE), ("정답 조문 수", HOPS)):
        print(f"  {key}별 상위10 정답비율: 기본 / dense / 가장 센 상대 / v4")
        for v in sorted(set(grp[q] for q in qs), key=str):
            sub = [q for q in qs if grp[q] == v]
            vals = [mean(per[n], "r10", sub) if n in per else float("nan") for n in ("기본 RAG (BM25)", "dense (bge-m3)", best, "KORE v4")]
            print(f"    {str(v):8s} n={len(sub):3d} " + " ".join(f"{x:.3f}" for x in vals))
    return best

best_l = report(ql, pl, "시험 나 klay")
if qe and ql:
    common = sorted(set(qe) & set(ql))
    eb = max([n for n in pe if n.startswith("[") or n.startswith("기본") or n.startswith("dense") or n.startswith("Qwen3")],
             key=lambda n: mean(pe[n], "r10"))
    lb = max([n for n in pl if not n.startswith("_")], key=lambda n: mean(pl[n], "r10"))
    print(f"\n== [질문 1] 격차 (상위 10 정답 비율)")
    print(f"  전문가 가장 센 = {eb} {mean(pe[eb],'r10'):.3f}, 일반인 가장 센 = {lb} {mean(pl[lb],'r10'):.3f}")
    d, lo, hi, *_ = boot(pl[lb], pe[eb], common); print(f"  일반인 가장 센 − 전문가 가장 센 {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    d, lo, hi, *_ = boot(pe["기본 RAG (BM25)"], pl["기본 RAG (BM25)"], common); print(f"  전문가 기본 − 일반인 기본 {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    eB, lB = mean(pe["기본 RAG (BM25)"], "r10"), mean(pl["기본 RAG (BM25)"], "r10")
    for n in [lb, "KORE v4", "[표준] dense→bge재순위", "dense (bge-m3)"]:
        if n in pl:
            print(f"  격차 메운 비율 {n}: {(mean(pl[n],'r10') - lB) / (eB - lB):.0%}")
if qh:
    report(qh, ph, "시험 다 khum(사람판)")

# ----------------------------- v4-Lite: 성능은 같은가, 얼마나 싼가 -----------------------------
COMP = {  # 구성마다 질문 하나에 거치는 부품(사전 지정 6-2절)
    "기본 RAG (BM25)": ["bm25_search"],
    "dense (bge-m3)": ["embed_search_bge"],
    "[표준] dense→bge재순위": ["embed_search_bge", "ce_20docs"],
    "[표준] 하이브리드→bge재순위": ["embed_search_bge", "bm25_search", "ce_20docs"],
    "[HyDE]→bge재순위": ["gen_hyde", "embed_search_bge", "embed_search_bge", "ce_20docs"],
    "[RAG-Fusion]→bge재순위": ["gen_multi"] + ["embed_search_bge", "bm25_search"] * 4 + ["ce_20docs"],
    "[센 모델] Qwen3 4B 두 모델": ["embed_search_qemb4", "qrr4_20docs"],
    "[센 조합] 세 검색기→Qwen3재순위": ["embed_search_bge", "bm25_search", "embed_search_qemb4", "qrr4_20docs"],
    "[센 모델 8B] Qwen3 8B 두 모델": ["embed_search_qemb8", "qrr8_20docs"],
    "[작은 모델] Qwen3 0.6B 두 모델": ["embed_search_qemb06", "qrr06_20docs"],
    "KORE v4": ["embed_search_bge", "gen_rewrite", "embed_search_bge", "bm25_search", "embed_search_qemb4", "embed_search_qemb4",
                "judge_20docs", "ce_20docs", "qrr4_20docs"],
    "KORE v4-Lite": ["embed_search_bge", "gen_rewrite", "embed_search_bge", "bm25_search", "embed_search_qemb4", "embed_search_qemb4",
                     "qrr4_20docs"],
    "KORE v4-Lite 작은 판": ["embed_search_bge", "gen_rewrite", "embed_search_bge", "bm25_search", "embed_search_qemb06",
                           "embed_search_qemb06", "qrr06_20docs"],
}
MODELS = {"embed_search_bge": "bge", "ce_20docs": "ce", "embed_search_qemb4": "qemb4", "qrr4_20docs": "qrr4",
          "embed_search_qemb8": "qemb8", "qrr8_20docs": "qrr8", "embed_search_qemb06": "qemb06", "qrr06_20docs": "qrr06",
          "gen_rewrite": "gen", "gen_hyde": "gen", "gen_multi": "gen", "judge_20docs": "gen"}
B = RES.get("bench", {})

def cost(n):
    parts = COMP.get(n)
    if not parts or any(p not in B for p in parts):
        return None, None
    ms = sum(B[p]["ms_median"] for p in parts)
    vram = {}
    for p in parts:
        m = MODELS.get(p)
        if m:
            vram[m] = max(vram.get(m, 0), B[p]["vram_gb"])
    return ms, sum(vram.values())

def lite_report(qs, per, label):
    if "KORE v4" not in per or "KORE v4-Lite" not in per:
        return
    print(f"\n== [{label}] v4-Lite (상위 10 정답 비율, 비열등 여유 −0.03)")
    for n in ("KORE v4-Lite", "KORE v4-Lite 작은 판"):
        if n in per:
            d, lo, hi, a, b, c = boot(per[n], per["KORE v4"], qs)
            ok = "비열등(같은 성능으로 봄)" if lo > -0.03 else "비열등 못 보임"
            print(f"  {n} − KORE v4  {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  {a}/{b}/{c} → {ok}")
    if B:
        print(f"  비용표(질문 하나, 배치 1, 중앙값 ms 합 / 동시에 올릴 때 GPU 메모리 GB 합)  {RES['meta'].get('bench_note','')}")
        v4ms, _ = cost("KORE v4")
        for n in COMP:
            if n in per:
                ms, gb = cost(n)
                if ms is None:
                    print(f"    {n:34s} 상위10 {mean(per[n],'r10'):.3f}  (속도 기록 없음)")
                else:
                    rel = f"  v4 대비 {ms / v4ms:.2f}배" if v4ms else ""
                    print(f"    {n:34s} 상위10 {mean(per[n],'r10'):.3f}  {ms:8.0f} ms  {gb:5.1f} GB{rel}")
        print("  부품별:", {k: v["ms_median"] for k, v in B.items()})

lite_report(ql, pl, "시험 나 klay")
if qh:
    lite_report(qh, ph, "시험 다 khum")

print("\nstatus", RES["status"]); print("secs", RES.get("secs")); print("meta", {k: v for k, v in RES["meta"].items() if k != "doc_sha256"})
