"""KORE v7 채점. 사용: python3 score_k7.py <result_k3.json> <처음 받은 result_k7.json> [사람 질문까지 돈 뒤의 result_k7.json]
일반인 226문항의 고르기·판정은 언제나 "처음 받은" 파일로 한다(나중 파일은 사람 질문 점수만 쓴다. 시험 반을 본 뒤 구성이 바뀌지 않게).
규칙은 결과 전에 적어 둔 것(claude/KORE_v7_사전지정_2026-11-21.md 6절)을 그대로 코드로 옮겼다.
연습 반(113)에서만 고르고, 시험 반(113)에서 가장 센 상대(상위 100 → 기본 8B 재순위)와 겨룬다."""
import os
import sys, json, random
K3 = json.load(open(sys.argv[1], encoding="utf-8")); K7 = json.load(open(sys.argv[2], encoding="utf-8")); W = os.environ.get("KORE_WORK", "work")
K7H = json.load(open(sys.argv[3], encoding="utf-8")) if len(sys.argv) > 3 else K7
KB = json.load(open(f"{W}/secret/koblex_rebuilt.json")); G = {o["kid"]: set(o["gold_uid"]) for o in KB}
SPLIT = json.load(open(f"{W}/secret/koblex_split.json")); M = json.load(open(f"{W}/v5/corpus_meta.json"))
SIXL = {"대한민국헌법", "민법", "형법", "상법", "민사소송법", "형사소송법"}
S, A, T = K3["src"]["klay"], K3["rr8"]["klay"], K7.get("rr8T", {}).get("klay", {})
TAKE = K3["meta"]["take"]; GEN_FREE = ("idx", "nbr", "follow", "q4"); GEN = ("sub", "rw", "hop2"); TH = {**{p: 0.015 for p in GEN_FREE}, **{p: 0.03 for p in GEN}}
DEV = sorted(q for q in S if SPLIT[q] == "dev"); TEST = sorted(q for q in S if SPLIT[q] == "test")
print("단계:", K7["status"]); print("훈련:", json.dumps(K7.get("train", {}), ensure_ascii=False))
def cands(q, depth, paths):
    out = list(S[q]["q"][:depth])
    for p in paths:
        for key in (sorted(k for k in S[q] if k.startswith("sub")) if p == "sub" else [p]):
            for i in S[q].get(key, [])[:TAKE.get(p, 10 ** 6)]:
                if i not in out: out.append(i)
    return out
TOP_OK = all(str(d) in T.get(q, {}) for q in S for d in S[q]["q"][:100])
FULL = all(str(d) in T.get(q, {}) for q in S for d in cands(q, 100, GEN_FREE + GEN))
print(f"가르친 점수: 상위 100 {'다 있음' if TOP_OK else '빠진 것 있음'}, 나머지 길 {'다 있음' if FULL else '빠진 것 있음 → 상위 100까지만으로 판정'}")
if not TOP_OK: sys.exit("상위 100의 가르친 점수가 빠져 있어 판정할 수 없다")
same = sum(1 for q in S for d in S[q]["q"][:100] if abs(T[q][str(d)] - A[q][str(d)]) < 1e-6); tot = 100 * len(S)
print(f"가르친 점수가 기본 점수와 똑같은 문서 {same}/{tot}" + ("  ← 거의 다 같다. 덧붙임이 안 실렸을 수 있다!" if same > 0.9 * tot else ""))
def ranked(q, cfg):
    depth, paths, mode = cfg; c = cands(q, depth, paths); pos = {d: n for n, d in enumerate(c)}; a, t = A[q], T[q]
    sc = {"A": lambda d: a[str(d)], "T": lambda d: t[str(d)], "TA": lambda d: t[str(d)] + a[str(d)]}[mode]
    return sorted(c, key=lambda d: (-sc(d), pos[d]))
def met(q, cfg):
    rk = ranked(q, cfg); g = G[q]; first = next((n for n, d in enumerate(rk[:10], 1) if d in g), None)
    return {"r10": len(g & set(rk[:10])) / len(g), "all10": float(g <= set(rk[:10])), "r3": len(g & set(rk[:3])) / len(g), "mrr": 1 / first if first else 0.0, "pool": len(g & set(rk)) / len(g)}
CACHE = {}
def per(cfg):
    if cfg not in CACHE: CACHE[cfg] = {q: met(q, cfg) for q in S}
    return CACHE[cfg]
def avg(cfg, m, qs): p = per(cfg); return sum(p[q][m] for q in qs) / len(qs)
def boot(c1, c2, qs, m="r10"):
    rng = random.Random(0); a, b = per(c1), per(c2); d = [a[q][m] - b[q][m] for q in qs]; n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in d) / n for _ in range(5000))
    return sum(d) / n, bs[125], bs[4874], sum(x > 0 for x in d), sum(x < 0 for x in d)
MODE = {"A": "기본 점수", "T": "가르친 점수", "TA": "가르친 점수 + 기본 점수"}
name = lambda cfg: f"상위 {cfg[0]}" + "".join(" + " + p for p in cfg[1]) + f" [{MODE[cfg[2]]}]"
BASE = (100, (), "A"); O1 = (20, (), "A")

print("\n== 연습 반에서 고르기(가르친 점수)")
for d in (20, 50, 100):
    c = (d, (), "T"); b = (d, (), "A")
    print(f"  깊이 {d:3d}: 상위10 {avg(c,'r10',DEV):.3f} (기본 점수로는 {avg(b,'r10',DEV):.3f})  모두 {avg(c,'all10',DEV):.3f}  MRR {avg(c,'mrr',DEV):.3f}  후보에 든 정답 {avg(c,'pool',DEV):.3f}")
cur = max(((d, (), "T") for d in (20, 50, 100)), key=lambda c: (round(avg(c, "r10", DEV), 6), -c[0])); print(f"  → 깊이 {cur[0]}")
while FULL:
    best = None
    for p in GEN_FREE + GEN:
        if p in cur[1]: continue
        c = (cur[0], cur[1] + (p,), "T"); g = avg(c, "r10", DEV) - avg(cur, "r10", DEV); dm = avg(c, "mrr", DEV) - avg(cur, "mrr", DEV); ok = g >= TH[p] and dm >= -0.01
        print(f"    + {p:6s} 상위10 {g:+.3f} (기준 {TH[p]:+.3f})  MRR {dm:+.3f}  후보 정답 {avg(c,'pool',DEV):.3f} {'통과' if ok else ''}")
        if ok and (best is None or g > best[0]): best = (g, c)
    if not best: break
    cur = best[1]; print(f"  → 넣음: {name(cur)}")
c = (cur[0], cur[1], "TA"); g = avg(c, "r10", DEV) - avg(cur, "r10", DEV); dm = avg(c, "mrr", DEV) - avg(cur, "mrr", DEV)
print(f"    점수 합(가르친 + 기본): 상위10 {g:+.3f} (기준 +0.015)  MRR {dm:+.3f}")
if g >= 0.015: cur = c
V7 = cur; REF = max((BASE, (100, ("idx",), "A")), key=lambda c: avg(c, "r10", DEV)) if FULL else BASE     # 가르치지 않은 모델로 고른 가장 좋은 구성
gate = avg(V7, "r10", DEV) - avg(REF, "r10", DEV); ADOPT = gate >= 0.015
print(f"  고른 구성: {name(V7)}  연습 반 상위10 {avg(V7,'r10',DEV):.3f}, 가르치지 않은 모델의 가장 좋은 구성({name(REF)}) {avg(REF,'r10',DEV):.3f}, 차이 {gate:+.3f} (채택 문턱 +0.015) → {'채택' if ADOPT else '채택 안 함(가르쳐도 연습 반에서 안 올랐다. 아래 시험 반 숫자는 참고)'}")

print("\n== 시험 반. 상위10 정답비율 / 상위10에 모두 / 상위3 / MRR")
rows = [("상대: 상위 20 → 기본 8B 재순위", O1), ("가장 센 상대: 상위 100 → 기본 8B 재순위", BASE), ("KORE v7: " + name(V7), V7)]
rows += [("(참고) " + name(c), c) for c in ((100, (), "T"), (100, (), "TA"), (20, (), "T")) if c != V7]
for n, c in rows: print(f"  {n:64s} {avg(c,'r10',TEST):.3f} {avg(c,'all10',TEST):.3f} {avg(c,'r3',TEST):.3f} {avg(c,'mrr',TEST):.3f}")
for m in ("r10", "all10", "mrr"):
    d, lo, hi, up, dn = boot(V7, BASE, TEST, m); v = ("이김" if lo > 0 else ("짐" if hi < 0 else "판단 불가")) if m == "r10" else ""
    print(f"  KORE v7 − 가장 센 상대 [{m}] {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  높/낮 {up}/{dn} {v}{'' if ADOPT or m != 'r10' else ' (채택 안 한 구성이라 참고)'}")
d, lo, hi, up, dn = boot(V7, O1, TEST); print(f"  (참고) KORE v7 − 상위 20 → 기본 8B 재순위 [r10] {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  높/낮 {up}/{dn}")
print("\n== 시험 반 나눠 보기(상위10, 판정 아님): 가장 센 상대 / v7")
six = lambda q: any(M[d]["law"] in SIXL for d in G[q])
for lab, qs in (("육법에 정답", [q for q in TEST if six(q)]), ("그 밖", [q for q in TEST if not six(q)])) + tuple((f"조문 {h}개", [q for q in TEST if len(G[q]) == h]) for h in (1, 2, 3)):
    if qs: print(f"  {lab} n={len(qs)}: {avg(BASE,'r10',qs):.3f} / {avg(V7,'r10',qs):.3f}   (모두 {avg(BASE,'all10',qs):.3f} / {avg(V7,'all10',qs):.3f})")
print("\n== 참고: 226문항 전체(고르는 데 쓴 반이 섞여 판정에는 안 쓴다)")
for n, c in rows[:3]: print(f"  {n:64s} {avg(c,'r10',list(S)):.3f} {avg(c,'all10',list(S)):.3f} {avg(c,'mrr',list(S)):.3f}")

# 사람이 쓴 질문(있을 때만): 같은 깊이·같은 점수 방식으로, 길은 쓰지 않는다(사람 질문에는 다른 길의 후보를 모으지 않았다)
HS, HT, HA = K7H.get("src", {}).get("khum", {}), K7H.get("rr8T", {}).get("khum", {}), K7H.get("rr8", {}).get("khum", {})
if HS:
    H = {h["hid"]: h["kid"] for h in json.load(open(sys.argv[4] if len(sys.argv) > 4 else f"{W}/secret/key_비공개.json", encoding="utf-8"))}
    def hmet(hid, depth, mode):
        c = HS[hid]["q"][:depth]; pos = {d: n for n, d in enumerate(c)}; a, t = HA[hid], HT[hid]
        sc = {"A": lambda d: a[str(d)], "T": lambda d: t[str(d)], "TA": lambda d: t[str(d)] + a[str(d)]}[mode]
        rk = sorted(c, key=lambda d: (-sc(d), pos[d])); g = G[H[hid]]; return len(g & set(rk[:10])) / len(g)
    def hboot(ids):
        d = [hmet(h, V7[0], V7[2]) - hmet(h, 100, "A") for h in ids]; rng = random.Random(0); n = len(d)
        bs = sorted(sum(d[rng.randrange(n)] for _ in d) / n for _ in range(5000)); return sum(d) / n, bs[125], bs[4874], sum(x > 0 for x in d), sum(x < 0 for x in d)
    ids = sorted(h for h in HS if h in H); strict = [h for h in ids if SPLIT[H[h]] == "test"]
    print(f"\n== 사람이 쓴 질문 {len(ids)}개 (구성: 상위 {V7[0]} [{MODE[V7[2]]}], 상대: 상위 100 → 기본 8B 재순위)")
    for lab, qs in (("시험 반에 속한 것(엄격한 판정)", strict), ("전체(참고)", ids)):
        if qs:
            d, lo, hi, up, dn = hboot(qs); b = sum(hmet(h, 100, "A") for h in qs) / len(qs); v = sum(hmet(h, V7[0], V7[2]) for h in qs) / len(qs)
            print(f"  {lab} n={len(qs)}: 상대 {b:.3f} / v7 {v:.3f}  차이 {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  높/낮 {up}/{dn} {'이김' if lo > 0 else ('짐' if hi < 0 else '판단 불가')}")
