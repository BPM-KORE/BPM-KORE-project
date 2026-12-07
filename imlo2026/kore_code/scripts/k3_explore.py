"""단계 3 탐색(연습 반만 본다. 시험 반은 건드리지 않는다). 사용: python3 k3_explore.py real3/result_k3.json"""
import os
import sys, json, collections
R = json.load(open(sys.argv[1])); W = os.environ.get("KORE_WORK", "work")
GOLD = {o["kid"]: set(o["gold_uid"]) for o in json.load(open(f"{W}/secret/koblex_rebuilt.json"))}
HOPS = {o["kid"]: o["n_hops"] for o in json.load(open(f"{W}/secret/koblex_rebuilt.json"))}
SPLIT = json.load(open(f"{W}/secret/koblex_split.json")); S, RR, RB = R["src"]["klay"], R["rr8"]["klay"], R["rr8B"]["klay"]
SIM = R["sim"]["klay"]; T = R["meta"]["take"]; DEV = sorted(q for q in S if SPLIT[q] == "dev")
def cands(q, depth, paths):
    out = list(S[q]["q"][:depth])
    for p in paths:
        for key in (sorted(k for k in S[q] if k.startswith("sub")) if p == "sub" else [p]):
            for i in S[q].get(key, [])[:T.get(p, 10 ** 6)]:
                if i not in out: out.append(i)
    return out
def r10(rk, g): return len(g & set(rk[:10])) / len(g)
ALLP = ("idx", "nbr", "follow", "q4", "sub", "rw", "hop2")
# 1) 지금 구성(상위 100)에서 정답이 어디서 새는가
where = collections.Counter(); tot = 0; rank_of = []
for q in DEV:
    c = cands(q, 100, ()); rk = sorted(c, key=lambda d: (-RR[q][str(d)], c.index(d))); full = cands(q, 100, ALLP)
    for g in GOLD[q]:
        tot += 1
        if g in rk[:10]: where["상위 10 안"] += 1
        elif g in rk:
            n = rk.index(g) + 1; rank_of.append(n); where["후보 100 안인데 재순위가 11~20위로" if n <= 20 else "후보 100 안인데 재순위가 21위 밖으로"] += 1
        elif g in full: where["상위 100 밖, 다른 길이 찾음"] += 1
        else: where["어느 길도 못 찾음"] += 1
print(f"== 연습 반 정답 조문 {tot}개가 어디에 있나(상위 100 → 8B 재순위)")
for k, v in where.most_common(): print(f"  {k}: {v}개 ({v / tot:.1%})")
# 2) 다른 길이 찾아 준 정답을 재순위가 몇 위에 두나
ranks = []
for q in DEV:
    base = set(cands(q, 100, ())); full = cands(q, 100, ALLP); rk = sorted(full, key=lambda d: (-RR[q][str(d)], full.index(d)))
    ranks += [rk.index(g) + 1 for g in GOLD[q] if g in full and g not in base]
print(f"== 다른 길이 새로 찾은 정답 {len(ranks)}개의 재순위 등수: 10위 안 {sum(r <= 10 for r in ranks)}, 11~20위 {sum(10 < r <= 20 for r in ranks)}, 21위 밖 {sum(r > 20 for r in ranks)}")
# 3) 완벽한 재순위라면(후보 안 정답을 전부 위로): 상한
for name, paths in (("상위 100", ()), ("상위 100 + idx", ("idx",)), ("모든 길", ALLP)):
    ub = sum(min(10, len(GOLD[q] & set(cands(q, 100, paths)))) / len(GOLD[q]) for q in DEV) / len(DEV)
    c = lambda q: cands(q, 100, paths)
    now = sum(r10(sorted(c(q), key=lambda d: (-RR[q][str(d)], c(q).index(d))), GOLD[q]) for q in DEV) / len(DEV)
    print(f"== {name}: 지금 {now:.3f}, 재순위가 완벽하면 {ub:.3f}")
# 4) 돈 안 드는 조합: 재순위 등수와 임베딩 등수를 섞기(RRF), 두 지시문 합
def fused(q, k, w):
    c = cands(q, 100, ()); rk = sorted(c, key=lambda d: (-RR[q][str(d)], c.index(d))); rp = {d: n for n, d in enumerate(rk)}
    return sorted(c, key=lambda d: -(1 / (k + rp[d]) + w / (k + c.index(d))))
base = sum(r10(sorted(cands(q, 100, ()), key=lambda d: (-RR[q][str(d)], cands(q, 100, ()).index(d))), GOLD[q]) for q in DEV) / len(DEV)
print(f"== 재순위 등수 + 임베딩 등수 섞기(연습 반, 기준 {base:.3f})")
for k in (10, 60):
    print("  k=%d: " % k + "  ".join(f"w={w}: {sum(r10(fused(q, k, w), GOLD[q]) for q in DEV) / len(DEV) - base:+.3f}" for w in (0.25, 0.5, 1.0)))
# 5) 조문 수별
for h in (1, 2, 3):
    qs = [q for q in DEV if len(GOLD[q]) == h]
    c = lambda q: cands(q, 100, ())
    v = sum(r10(sorted(c(q), key=lambda d: (-RR[q][str(d)], c(q).index(d))), GOLD[q]) for q in qs) / len(qs)
    print(f"== 정답 조문 {h}개 문항 n={len(qs)}: 상위10 {v:.3f}")
# 6) 색인(idx)이 붙은 법과 아닌 법
import re
M = json.load(open(f"{W}/v5/corpus_meta.json")); print("meta keys", list(M.keys())[:6] if isinstance(M, dict) else type(M))
