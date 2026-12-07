"""단계 1 결과의 탐색 분석(사전 지정 밖, 성과로 쓰지 않음). v5 설계 재료."""
import json, random, sys
R = json.load(open(sys.argv[1])); G = {o["kid"]: set(o["gold_uid"]) for o in json.load(open("secret/koblex_rebuilt.json"))}
K = 60
def rrf(ls, n=100):
    sc = {}
    for l in ls:
        for r, d in enumerate(l, 1): sc[d] = sc.get(d, 0) + 1 / (K + r)
    return sorted(sc, key=lambda d: (-sc[d], d))[:n]
def rec(rk, q, k): return len(G[q] & set(rk[:k])) / len(G[q])
def boot(a, b):
    rng = random.Random(0); d = [x - y for x, y in zip(a, b)]; n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in d) / n for _ in range(5000))
    return f"{sum(d)/n:+.3f} [{bs[125]:+.3f}, {bs[4874]:+.3f}]"
L = R["rank"]["klay"]; E = R["rank"]["kexp"]; qs = sorted(L)
m = lambda f: [f(q) for q in qs]; avg = lambda v: round(sum(v) / len(v), 3)
print("== 깊이별 정답 비율(klay): 상위 10 / 20 / 50 / 100")
for name, key in (("BM25", "q:bm25"), ("bge-m3", "q:dense"), ("Qwen3 4B 임베딩", "q:qemb"), ("Qwen3 8B 임베딩", "q:qemb8"), ("Qwen3 0.6B 임베딩", "q:qemb06"),
                  ("bge-m3 + 재작성 질문", "rwg:dense"), ("BM25 + 재작성 질문", "rwg:bm25"), ("bge-m3 + HyDE 글", "hyde:dense")):
    print(f"  {name:22s}", *[avg(m(lambda q: rec(L[q][key], q, k))) for k in (10, 20, 50, 100)])
print("== 같은 것 kexp(전문가)")
for name, key in (("BM25", "q:bm25"), ("bge-m3", "q:dense"), ("Qwen3 4B 임베딩", "q:qemb"), ("Qwen3 8B 임베딩", "q:qemb8")):
    print(f"  {name:22s}", *[avg(m(lambda q: rec(E[q][key], q, k))) for k in (10, 20, 50, 100)])
print("== 재작성 효과(상위 10, klay)")
print("  bge: 재작성 − 원 질문", boot(m(lambda q: rec(L[q]["rwg:dense"], q, 10)), m(lambda q: rec(L[q]["q:dense"], q, 10))))
print("  BM25: 재작성 − 원 질문", boot(m(lambda q: rec(L[q]["rwg:bm25"], q, 10)), m(lambda q: rec(L[q]["q:bm25"], q, 10))))
print("  bge: HyDE 글 − 원 질문", boot(m(lambda q: rec(L[q]["hyde:dense"], q, 10)), m(lambda q: rec(L[q]["q:dense"], q, 10))))
print("  bge: RRF(원, 재작성) − 원", boot(m(lambda q: rec(rrf([L[q]["q:dense"], L[q]["rwg:dense"]]), q, 10)), m(lambda q: rec(L[q]["q:dense"], q, 10))))
print("== 후보 묶음 상위 20에 든 정답 비율(klay)")
P = {"8B 임베딩만": lambda q: L[q]["q:qemb8"], "RRF(8B, 4B)": lambda q: rrf([L[q]["q:qemb8"], L[q]["q:qemb"]]),
     "RRF(8B, bge, BM25) = 세 검색기": lambda q: rrf([L[q]["q:dense"], L[q]["q:bm25"], L[q]["q:qemb8"]]),
     "RRF(8B, bge 재작성)": lambda q: rrf([L[q]["q:qemb8"], L[q]["rwg:dense"]]),
     "RRF(8B, bge 재작성, BM25 재작성)": lambda q: rrf([L[q]["q:qemb8"], L[q]["rwg:dense"], L[q]["rwg:bm25"]])}
base = m(lambda q: rec(P["8B 임베딩만"](q), q, 20))
for n, f in P.items():
    v20 = m(lambda q: rec(f(q), q, 20)); print(f"  {n:34s} 상위20 {avg(v20)}  상위100 {avg(m(lambda q: rec(f(q), q, 100)))}  (8B만과 차이 {boot(v20, base)})")
print("== 8B 두 모델: 후보 20 → 재순위. 후보에 든 정답 중 상위 10·3에 올린 비율")
qrr8 = R["qrr8"]["klay"]
def rr(q):
    c = L[q]["q:qemb8"][:20]; pos = {d: i for i, d in enumerate(c)}
    return sorted(c, key=lambda d: (-qrr8[q][str(d)], pos[d]))
inpool = sum(len(G[q] & set(L[q]["q:qemb8"][:20])) for q in qs); top10 = sum(len(G[q] & set(rr(q)[:10])) for q in qs); top3 = sum(len(G[q] & set(rr(q)[:3])) for q in qs)
tot = sum(len(G[q]) for q in qs); in100 = sum(len(G[q] & set(L[q]["q:qemb8"])) for q in qs)
print(f"  정답 {tot}개 중: 8B 상위 100 안 {in100} ({in100/tot:.1%}), 상위 20 안 {inpool} ({inpool/tot:.1%}), 재순위 뒤 상위 10 안 {top10}, 상위 3 안 {top3}")
print("== 정답 조문 수별(klay, 8B 두 모델): 상위 10 정답 비율 / 상위 10에 모두")
for h in (1, 2, 3):
    sub = [q for q in qs if len(G[q]) == h]
    print(f"  {h}개 n={len(sub)}: {avg([rec(rr(q), q, 10) for q in sub])} / {avg([float(G[q] <= set(rr(q)[:10])) for q in sub])} | 8B 임베딩 상위 100에 모두 {avg([float(G[q] <= set(L[q]['q:qemb8'])) for q in sub])}")
