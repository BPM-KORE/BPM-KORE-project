"""KORE v5 단계 2(연습장) 채점. 사용: python3 score_k2.py <result_k2.json> [v5/dev_final.json]
job이 모아 둔 후보와 재순위 점수로 구성을 조립해 견준다. 연습장이라 여기서 부품을 고른다(시험장은 건드리지 않는다)."""
import os
import sys, json, random, collections
R = json.load(open(sys.argv[1], encoding="utf-8"))
D = {d["wid"]: d for d in json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get("KORE_WORK", "work"), "v5", "dev_final.json"), encoding="utf-8"))}
G = {w: set(d["gold"]) for w, d in D.items()}
S = R["src"]["dlay"]; qs = sorted(S)
print("status", R["status"]); print("질문", len(qs), "| 질문당 모은 후보 평균", R["meta"].get("union_size_mean"))

def uni(q, names, take):
    out = []
    for n in names:
        for key in ([k for k in S[q] if k.startswith("sub")] if n == "sub" else [n]):
            for i in S[q].get(key, [])[:take.get(n, 10 ** 6)]:
                if i not in out:
                    out.append(i)
    return out

def rank(q, cands, key="rr8", sset="dlay"):
    sc = R[key].get(sset, {}).get(q, {}); pos = {d: n for n, d in enumerate(cands)}
    miss = [d for d in cands if str(d) not in sc]
    return sorted([d for d in cands if str(d) in sc], key=lambda d: (-sc[str(d)], pos[d])), len(miss)

def cascade(q, cands, keep):
    first, _ = rank(q, cands, "rr06")
    return rank(q, first[:keep])

T = R["meta"]["take"]
V = collections.OrderedDict()
V["임베딩만(8B)"] = lambda q: (S[q]["q"], 0)
V["임베딩만(8B, 맞춤 지시문)"] = lambda q: (S[q]["qB"], 0)
V["기준선: 상위 20 → 8B 재순위"] = lambda q: rank(q, S[q]["q"][:20])
V["깊게 50"] = lambda q: rank(q, S[q]["q"][:50])
V["깊게 100"] = lambda q: rank(q, S[q]["q"][:100])
V["깊게 100, 재순위 맞춤 지시문"] = lambda q: rank(q, S[q]["q"][:100], "rr8B")
V["깊게 100 + 맞춤 지시문 후보 50"] = lambda q: rank(q, uni(q, ["q", "qB"], T))
V["깊게 100 + 나눠 묻기"] = lambda q: rank(q, uni(q, ["q", "sub"], T))
V["깊게 100 + 재작성"] = lambda q: rank(q, uni(q, ["q", "rw"], T))
V["깊게 100 + 되묻기"] = lambda q: rank(q, uni(q, ["q", "hop2"], T))
V["깊게 100 + 닮은 조문"] = lambda q: rank(q, uni(q, ["q", "nbr"], T))
V["깊게 100 + 따라가기"] = lambda q: rank(q, uni(q, ["q", "follow"], T))
V["깊게 100 + 나눠 묻기 + 따라가기"] = lambda q: rank(q, uni(q, ["q", "sub", "follow"], T))
V["전부 모으기"] = lambda q: rank(q, uni(q, ["q", "qB", "sub", "rw", "hop2", "nbr", "follow"], T))
V["전부 모으기, 생성 없이(Fast)"] = lambda q: rank(q, uni(q, ["q", "qB", "nbr", "follow"], T))
V["전부 모으기 → 0.6B로 30개 → 8B(두 단)"] = lambda q: cascade(q, uni(q, ["q", "qB", "sub", "rw", "hop2", "nbr", "follow"], T), 30)
V["전부 모으기 → 0.6B 재순위만(작은 판)"] = lambda q: rank(q, uni(q, ["q", "qB", "sub", "rw", "hop2", "nbr", "follow"], T), "rr06")
V["상위 20 → 0.6B 재순위"] = lambda q: rank(q, S[q]["q"][:20], "rr06")

def met(rk, g):
    first = next((n for n, d in enumerate(rk[:10], 1) if d in g), None)
    return {"r10": len(g & set(rk[:10])) / len(g), "all10": float(g <= set(rk[:10])), "r3": len(g & set(rk[:3])) / len(g),
            "mrr": 1 / first if first else 0.0, "pool": len(g & set(rk)) / len(g), "n": len(rk)}
P, MISS = {}, {}
for name, f in V.items():
    try:
        rows = {q: f(q) for q in qs}
    except KeyError as e:
        print(f"  (건너뜀) {name}: {e} 없음"); continue
    P[name] = {q: met(rk, G[q]) for q, (rk, _) in rows.items()}; MISS[name] = sum(m for _, m in rows.values())
avg = lambda name, m, sub=None: sum(P[name][q][m] for q in (sub or qs)) / len(sub or qs)
def boot(a, b, m="r10"):
    rng = random.Random(0); d = [P[a][q][m] - P[b][q][m] for q in qs]; n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in d) / n for _ in range(5000))
    return f"{sum(d) / n:+.3f} [{bs[125]:+.3f}, {bs[4874]:+.3f}]"
ref = "깊게 100" if "깊게 100" in P else next(iter(P))
print(f"\n== 연습장 일반인 질문 {len(qs)}개. 상위10 정답비율 / 상위10에 모두 / 상위3 / MRR / 후보에 든 정답 / 후보 수 | '{ref}'와 차이(상위10) | 점수 없는 후보")
for name in P:
    print(f"  {name:38s} {avg(name,'r10'):.3f} {avg(name,'all10'):.3f} {avg(name,'r3'):.3f} {avg(name,'mrr'):.3f} {avg(name,'pool'):.3f} {avg(name,'n'):6.1f} | {boot(name, ref)} | {MISS[name]}")
print("\n== 정답 조문 수별 상위10에 모두")
for h in (1, 2, 3):
    sub = [q for q in qs if len(G[q]) == h]
    print(f"  {h}개 n={len(sub)}: " + " / ".join(f"{n} {avg(n,'all10',sub):.3f}" for n in ("기준선: 상위 20 → 8B 재순위", "깊게 100", "전부 모으기") if n in P))
print("\n== 길마다 새로 가져온 정답(깊게 100에 없던 것)")
tot = sum(len(G[q]) for q in qs); base = sum(len(G[q] & set(S[q]["q"][:100])) for q in qs); print(f"  정답 {tot}개 중 8B 상위 100 안 {base}")
for n in ("qB", "sub", "rw", "hop2", "nbr", "follow"):
    new = sum(len((G[q] & set(uni(q, [n], T))) - set(S[q]["q"][:100])) for q in qs); size = sum(len(set(uni(q, [n], T)) - set(S[q]["q"][:100])) for q in qs) / len(qs)
    print(f"  {n:7s} 새 정답 {new:3d}개, 질문당 새 후보 {size:5.1f}개")
if "dexp" in R["src"]:
    E = R["src"]["dexp"]; v = []
    for q in qs:
        rk, _ = rank(q, E[q]["q"][:20], "rr8", "dexp"); v.append(len(G[q] & set(rk[:10])) / len(G[q]))
    print(f"\n== 전문가 질문, 상위 20 → 8B 재순위: {sum(v) / len(v):.3f}  (임베딩만 {sum(len(G[q] & set(E[q]['q'][:10])) / len(G[q]) for q in qs) / len(qs):.3f})")
