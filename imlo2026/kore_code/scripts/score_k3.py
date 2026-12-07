"""KORE v5 단계 3 채점. 사용: python3 score_k3.py <result_k3.json>
규칙은 결과 전에 적어 둔 것(claude/KORE_v5_단계3_사전지정_2026-11-21.md)을 그대로 코드로 옮겼다.
1) 연습 반(113)에서만 구성을 고른다  2) 고른 구성을 시험 반(113)에서 한 번 잰다. 시험 반을 보고 다시 고르지 않는다."""
import os
import sys, json, random, collections
R = json.load(open(sys.argv[1], encoding="utf-8")); W = os.environ.get("KORE_WORK", "work")
G = {o["kid"]: set(o["gold_uid"]) for o in json.load(open(f"{W}/secret/koblex_rebuilt.json"))}
SPLIT = json.load(open(f"{W}/secret/koblex_split.json")); M = json.load(open(f"{W}/v5/corpus_meta.json"))
BIG = {"민법", "형법", "형사소송법", "상법", "공직선거법"}
S, RR, RB = R["src"]["klay"], R["rr8"]["klay"], R.get("rr8B", {}).get("klay", {})
DEV = sorted(q for q in S if SPLIT[q] == "dev"); TEST = sorted(q for q in S if SPLIT[q] == "test")
T = R["meta"]["take"]; GEN_FREE = ("nbr", "follow", "q4"); GEN = ("sub", "rw", "hop2"); IDX = ("idx",)   # idx: 조문에 붙여 둔 일반인 질문으로 찾기(질문 때 생성 없음)
TH = {**{p: 0.015 for p in GEN_FREE + IDX}, **{p: 0.03 for p in GEN}}
print("status", R["status"]); print(f"연습 반 {len(DEV)}, 시험 반 {len(TEST)}, 질문당 모은 후보 평균 {R['meta'].get('union_size_mean')}")

def cands(q, depth, paths):
    out = list(S[q]["q"][:depth])
    for p in paths:
        for key in (sorted(k for k in S[q] if k.startswith("sub")) if p == "sub" else [p]):
            for i in S[q].get(key, [])[:T.get(p, 10 ** 6)]:
                if i not in out:
                    out.append(i)
    return out

def ranked(q, cfg):
    depth, paths, scoring = cfg
    c = cands(q, depth, paths); pos = {d: n for n, d in enumerate(c)}; a, b = RR[q], RB.get(q, {})
    sc = (lambda d: a[str(d)] + b.get(str(d), a[str(d)])) if scoring == "AB" else (lambda d: a[str(d)])
    return sorted(c, key=lambda d: (-sc(d), pos[d]))

def met(q, cfg):
    rk = ranked(q, cfg); g = G[q]; first = next((n for n, d in enumerate(rk[:10], 1) if d in g), None)
    return {"r10": len(g & set(rk[:10])) / len(g), "all10": float(g <= set(rk[:10])), "r3": len(g & set(rk[:3])) / len(g),
            "mrr": 1 / first if first else 0.0, "pool": len(g & set(rk)) / len(g)}
CACHE = {}
def per(cfg):
    key = (cfg[0], tuple(cfg[1]), cfg[2])
    if key not in CACHE:
        CACHE[key] = {q: met(q, cfg) for q in S}
    return CACHE[key]
def avg(cfg, m, qs): p = per(cfg); return sum(p[q][m] for q in qs) / len(qs)
def boot(c1, c2, qs, m="r10"):
    rng = random.Random(0); a, b = per(c1), per(c2); d = [a[q][m] - b[q][m] for q in qs]; n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in d) / n for _ in range(5000))
    return sum(d) / n, bs[125], bs[4874], sum(x > 0 for x in d), sum(x < 0 for x in d)
name = lambda cfg: f"상위 {cfg[0]}" + "".join(" + " + p for p in cfg[1]) + (" [두 지시문 점수 합]" if cfg[2] == "AB" else "")

def select(allowed, label):
    print(f"\n== [{label}] 연습 반에서 고르기")
    base = max(((d, (), "A") for d in (20, 50, 100)), key=lambda c: (round(avg(c, "r10", DEV), 6), -c[0]))
    for d in (20, 50, 100):
        c = (d, (), "A"); print(f"  깊이 {d:3d}: 상위10 {avg(c,'r10',DEV):.3f}  모두 {avg(c,'all10',DEV):.3f}  MRR {avg(c,'mrr',DEV):.3f}  후보에 든 정답 {avg(c,'pool',DEV):.3f}")
    cur = base; print(f"  → 깊이 {cur[0]}")
    while True:
        best = None
        for p in allowed:
            if p in cur[1]:
                continue
            c = (cur[0], cur[1] + (p,), "A"); g = avg(c, "r10", DEV) - avg(cur, "r10", DEV); dm = avg(c, "mrr", DEV) - avg(cur, "mrr", DEV)
            ok = g >= TH[p] and dm >= -0.01
            print(f"    + {p:6s} 상위10 {g:+.3f} (기준 {TH[p]:+.3f})  MRR {dm:+.3f}  모두 {avg(c,'all10',DEV)-avg(cur,'all10',DEV):+.3f}  후보 정답 {avg(c,'pool',DEV):.3f} {'통과' if ok else ''}")
            if ok and (best is None or g > best[0]):
                best = (g, c)
        if not best:
            break
        cur = best[1]; print(f"  → 넣음: {name(cur)}")
    if RB:
        c = (cur[0], cur[1], "AB"); g = avg(c, "r10", DEV) - avg(cur, "r10", DEV); dm = avg(c, "mrr", DEV) - avg(cur, "mrr", DEV)
        print(f"    두 지시문 점수 합: 상위10 {g:+.3f} (기준 +0.015)  MRR {dm:+.3f}")
        if g >= 0.015 and dm >= -0.01:
            cur = c
    print(f"  고른 구성: {name(cur)}  (연습 반 상위10 {avg(cur,'r10',DEV):.3f})")
    return cur

V5 = select(GEN_FREE + GEN, "KORE v5(색인 없이)"); V6 = select(IDX + GEN_FREE + GEN, "KORE v6 시범(색인 포함)"); FAST = select(IDX + GEN_FREE, "KORE v6-Fast(질문 때 생성 없음)")
# 재순위도 생성도 없는 판: 8B 임베딩 점수와 '붙여 둔 질문' 점수 중 큰 값으로 줄 세운다(미리 정한 식)
SIM = R["sim"]["klay"]; ART = R.get("idx", {}).get("art", {}).get("klay", {})
def noRR(q, use_idx):
    sc = dict(zip(S[q]["q"], SIM[q]["q"]))
    if use_idx:
        a = {tuple(k.split("|")[:1]) + (int(k.split("|")[1]), int(k.split("|")[2])): v for k, v in ART.get(q, [])}
        for d in S[q].get("idx", []):
            m = M[d]; v = a.get((m["law"], m["art"], m["sub"]))
            if v is not None: sc[d] = max(sc.get(d, -1), v)
    return sorted(sc, key=lambda d: (-sc[d], d))
def noRR_met(q, use_idx):
    rk = noRR(q, use_idx); g = G[q]; first = next((n for n, d in enumerate(rk[:10], 1) if d in g), None)
    return {"r10": len(g & set(rk[:10])) / len(g), "all10": float(g <= set(rk[:10])), "r3": len(g & set(rk[:3])) / len(g), "mrr": 1 / first if first else 0.0, "pool": 0}
CACHE[("emb", (), "A")] = {q: noRR_met(q, False) for q in S}; CACHE[("emb+idx", (), "A")] = {q: noRR_met(q, True) for q in S}
EMB, EMBIDX = ("emb", (), "A"), ("emb+idx", (), "A")
print(f"\n== [재순위 없는 판] 연습 반 상위10: 8B 임베딩만 {avg(EMB,'r10',DEV):.3f} → 붙여 둔 질문까지 {avg(EMBIDX,'r10',DEV):.3f}")
O1, O2 = (20, (), "A"), (100, (), "A")
print("\n== 시험 반(한 번만 본다). 상위10 정답비율 / 상위10에 모두 / 상위3 / MRR")
rows = [("상대: 8B 두 모델(상위 20 → 8B 재순위)", O1), ("상대: 8B 깊게(상위 100 → 8B 재순위)", O2), ("KORE v5: " + name(V5), V5), ("KORE v6 시범: " + name(V6), V6), ("KORE v6-Fast: " + name(FAST), FAST), ("(재순위 없음) 8B 임베딩만", EMB), ("(재순위 없음) KORE v6-Zero: 임베딩 + 붙여 둔 질문", EMBIDX)]
for n, c in rows:
    print(f"  {n:60s} {avg(c,'r10',TEST):.3f} {avg(c,'all10',TEST):.3f} {avg(c,'r3',TEST):.3f} {avg(c,'mrr',TEST):.3f}")
OPP = max((O1, O2), key=lambda c: avg(c, "r10", TEST))
for n, c in (("KORE v5", V5), ("KORE v6 시범", V6), ("KORE v6-Fast", FAST), ("KORE v6-Zero(재순위 없음)", EMBIDX)):
    for m in ("r10", "all10", "mrr"):
        d, lo, hi, up, dn = boot(c, OPP, TEST, m)
        v = ("이김" if lo > 0 else ("짐" if hi < 0 else "판단 불가")) if m == "r10" else ""
        print(f"  {n} − 가장 센 상대({name(OPP)}) [{m}] {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  높/낮 {up}/{dn} {v}")
d, lo, hi, up, dn = boot(EMBIDX, EMB, TEST); print(f"  KORE v6-Zero − 8B 임베딩만 [r10] {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  높/낮 {up}/{dn}")
SIXL = {"대한민국헌법", "민법", "형법", "상법", "민사소송법", "형사소송법"}
print("\n== 시험 반 나눠 보기(상위10): 상대 / v5 / v6 시범")
for lab, f in (("육법에 정답(색인을 붙인 법)", lambda q: any(M[u]["law"] in SIXL for u in G[q])), ("그 밖", lambda q: not any(M[u]["law"] in SIXL for u in G[q]))):
    sub = [q for q in TEST if f(q)]; print(f"  {lab} n={len(sub)}: {avg(OPP,'r10',sub):.3f} / {avg(V5,'r10',sub):.3f} / {avg(V6,'r10',sub):.3f}")
for h in (1, 2, 3):
    sub = [q for q in TEST if len(G[q]) == h]; print(f"  조문 {h}개 n={len(sub)}: {avg(OPP,'r10',sub):.3f} / {avg(V5,'r10',sub):.3f} / {avg(V6,'r10',sub):.3f}  (모두 {avg(OPP,'all10',sub):.3f} / {avg(V5,'all10',sub):.3f} / {avg(V6,'all10',sub):.3f})")
ALL = sorted(S)
print("\n== 참고: 226문항 전체(고르는 데 쓴 반이 섞여 판정에는 안 쓴다)")
for n, c in rows:
    print(f"  {n:60s} {avg(c,'r10',ALL):.3f} {avg(c,'all10',ALL):.3f} {avg(c,'mrr',ALL):.3f}")
print("  확인: '상위 20 → 8B 재순위'의 226문항 값은 단계 1의 0.704와 같아야 한다")
