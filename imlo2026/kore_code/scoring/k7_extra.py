"""KORE v7 보조 계산 + 독립 재계산. 사전지정 추가2(2026-11-21) 2~5절·8절. 판정에는 쓰지 않는다.
사용: python3 k7_extra.py <result_k3.json> <처음 받은 result_k7.json> <v7_train.zip>
score_k7.py 코드를 가져다 쓰지 않고 새로 짠 것이다(독립 재계산). 구성은 score_k7.py가 고른 것을 고정해서 쓴다:
  v7 = 상위 50 [가르친 점수], 상대 = 상위 100 → 기본 8B 재순위, 약한 상대 = 상위 20 → 기본 8B 재순위."""
import os
import sys, json, math, random, re, zipfile, collections
W = os.environ.get("KORE_WORK", "work")
K3 = json.load(open(sys.argv[1], encoding="utf-8")); K7 = json.load(open(sys.argv[2], encoding="utf-8"))
GOLD = {o["kid"]: [int(x) for x in o["gold_uid"]] for o in json.load(open(f"{W}/secret/koblex_rebuilt.json", encoding="utf-8"))}
LAY = {o["kid"]: o["lay"] for o in json.load(open(f"{W}/secret/koblex_rebuilt.json", encoding="utf-8"))}
SPLIT = json.load(open(f"{W}/secret/koblex_split.json")); META = json.load(open(f"{W}/v5/corpus_meta.json"))
SRC = K3["src"]["klay"]; RA = K3["rr8"]["klay"]; RT = K7["rr8T"]["klay"]
QS = sorted(SRC); DEV = [q for q in QS if SPLIT[q] == "dev"]; TEST = [q for q in QS if SPLIT[q] == "test"]
CFG = {"상대20": (20, "A"), "상대100": (100, "A"), "v7(50,T)": (50, "T"), "v7(100,T)": (100, "T")}
def ranked(q, depth, mode):
    c = [int(x) for x in SRC[q]["q"][:depth]]; R = RA if mode == "A" else RT
    return sorted(c, key=lambda d: (-R[q][str(d)], c.index(d))), c
def metrics(q, depth, mode):
    rk, c = ranked(q, depth, mode); g = set(GOLD[q]); top = rk[:10]; hit = [d in g for d in top]
    first = next((i for i, h in enumerate(hit, 1) if h), None)
    dcg = sum(1 / math.log2(i + 1) for i, h in enumerate(hit, 1) if h); idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(g), 10) + 1))
    return {"r10": len(g & set(top)) / len(g), "hit10": float(any(hit)), "all10": float(g <= set(top)), "r3": len(g & set(rk[:3])) / len(g),
            "mrr": 1 / first if first else 0.0, "ndcg10": dcg / idcg, "p10": sum(hit) / 10, "pool": len(g & set(c)) / len(g)}
MET = {n: {q: metrics(q, *cfg) for q in QS} for n, cfg in CFG.items()}
mean = lambda n, m, qs: sum(MET[n][q][m] for q in qs) / len(qs)
def boot(diffs, groups=None):
    rng = random.Random(0); n = len(diffs)
    if groups is None:
        bs = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(5000))
    else:
        ks = sorted(set(groups)); by = {k: [d for d, g in zip(diffs, groups) if g == k] for k in ks}; bs = []
        for _ in range(5000):
            tot = cnt = 0
            for _ in ks:
                v = by[ks[rng.randrange(len(ks))]]; tot += sum(v); cnt += len(v)
            bs.append(tot / cnt)
        bs.sort()
    return sum(diffs) / n, bs[125], bs[4874]
def pairdiff(a, b, m, qs): return [MET[a][q][m] - MET[b][q][m] for q in qs]

print("==== 독립 재계산 (score_k7.py와 별개로 새로 짠 코드) ====")
print(f"반 크기: 연습 {len(DEV)}, 시험 {len(TEST)}")
for lab, qs in (("연습 반", DEV), ("시험 반", TEST)):
    for n in CFG: print(f"  {lab} {n:10s} 상위10 정답비율 {mean(n,'r10',qs):.3f}  Hit@10 {mean(n,'hit10',qs):.3f}  MRR {mean(n,'mrr',qs):.3f}")
d, lo, hi = boot(pairdiff("v7(50,T)", "상대100", "r10", TEST))
print(f"  [주 비교] 시험 반 v7(상위 50 가르친 점수) − 상대(상위 100 기본) 상위10 정답비율 {d:+.3f} [{lo:+.3f}, {hi:+.3f}] → {'이김' if lo > 0 else ('짐' if hi < 0 else '판단 불가')}")
for m in ("hit10", "mrr"):
    d, lo, hi = boot(pairdiff("v7(50,T)", "상대100", m, TEST)); print(f"  시험 반 v7 − 상대 [{m}] {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
print("  score_k7.py 출력과 비교: 시험 반 상대100 0.737, v7 0.771, 차이 +0.034 [-0.012,+0.083], MRR 차이 +0.145 [+0.085,+0.206], 연습 반 v7 0.761")

print("\n==== 2절. 보조 지표 (상대 / v7) ====")
for lab, qs in (("연습 반", DEV), ("시험 반", TEST)):
    print(f" {lab}  (지표: 상위10정답비율, Hit@10, 모두@10, 상위3정답비율, MRR, nDCG@10, Precision@10)")
    for n in ("상대20", "상대100", "v7(50,T)", "v7(100,T)"):
        print("   " + f"{n:10s} " + "  ".join(f"{mean(n,m,qs):.3f}" for m in ("r10", "hit10", "all10", "r3", "mrr", "ndcg10", "p10")))
print(" (시험 반 나눠 보기·여러 지표는 '이겼다'의 근거로 쓰지 않는다)")

print("\n==== 3절. 어디서 놓쳤나 (정답 문서 수, 같은 후보 안에서 기본 점수 → 가르친 점수) ====")
def buckets(qs, depth):
    out = collections.Counter(); moved_up = moved_dn = 0; findA = findT = 0
    for q in qs:
        rA, c = ranked(q, depth, "A"); rT, _ = ranked(q, depth, "T"); a10 = set(rA[:10]); t10 = set(rT[:10]); cs = set(c)
        for d in GOLD[q]:
            ba = "맞힘" if d in a10 else ("고르기실패" if d in cs else "찾기실패"); bt = "맞힘" if d in t10 else ("고르기실패" if d in cs else "찾기실패")
            out[(ba, bt)] += 1; findA += ba == "찾기실패"; findT += bt == "찾기실패"
    return out, findA, findT
for depth in (50, 100):
    for lab, qs in (("연습 반", DEV), ("시험 반", TEST)):
        o, fa, ft = buckets(qs, depth); tot = sum(o.values())
        before = {k: sum(v for (a, b), v in o.items() if a == k) for k in ("맞힘", "고르기실패", "찾기실패")}; after = {k: sum(v for (a, b), v in o.items() if b == k) for k in before}
        print(f" 깊이 {depth} {lab} 정답 문서 {tot}개: 전 {before} → 후 {after}")
        print(f"    고르기실패→맞힘 {o[('고르기실패','맞힘')]}개, 맞힘→고르기실패 {o[('맞힘','고르기실패')]}개, 찾기실패 전/후 {fa}/{ft} {'(같음, 정상)' if fa == ft else '(다름 = 채점 오류!)'}")

print("\n==== 4절. 묶음(첫 정답 문서의 법) 단위 구간 (민감도, 판정은 질문 단위 구간) ====")
law = [META[GOLD[q][0]]["law"] for q in TEST]; print(f" 시험 반 묶음 수(법) {len(set(law))}")
dd = pairdiff("v7(50,T)", "상대100", "r10", TEST); d, lo, hi = boot(dd); d2, lo2, hi2 = boot(dd, law)
print(f" 질문 단위 {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  /  묶음 단위 {d2:+.3f} [{lo2:+.3f}, {hi2:+.3f}]")
cls = lambda lo, hi: "이김" if lo > 0 else ("짐" if hi < 0 else "판단 불가")
print(f" 결론: 질문 단위 {cls(lo,hi)}, 묶음 단위 {cls(lo2,hi2)} → {'같다' if cls(lo,hi)==cls(lo2,hi2) else '다르다. 확실하지 않다'}")

print("\n==== 5절. 교재와 시험 질문 겹침 (글자 3-gram 자카드) ====")
z = zipfile.ZipFile(sys.argv[3]); TXT = []; ARTS = set()
for n in sorted(z.namelist()):
    if n.endswith(".json"):
        for k, v in json.loads(z.read(n)).items():
            TXT.append(re.sub(r"\s+", " ", v));
            for part in k[2:].split("+"):
                lw, a, s = part.split("|"); ARTS.add((lw, int(a)))
print(f" 교재 글 {len(TXT)}개, 교재를 만든 조 {len(ARTS)}개")
grams = lambda t: {t[i:i + 3] for i in range(len(t) - 2)}
GS = [grams(t) for t in TXT]; post = collections.defaultdict(list)
for i, g in enumerate(GS):
    for x in g: post[x].append(i)
sizes = [len(g) for g in GS]
SIM = {}
for q in QS:
    g = grams(re.sub(r"\s+", " ", LAY[q])); cnt = collections.Counter()
    for x in g:
        for i in post.get(x, ()): cnt[i] += 1
    SIM[q] = max((c / (len(g) + sizes[i] - c) for i, c in cnt.items()), default=0.0)
v = sorted(SIM.values()); print(f" 질문별 가장 닮은 교재 글 유사도: 중앙값 {(v[112]+v[113])/2:.3f}, 최댓값 {v[-1]:.3f}, 0.5 이상 {sum(x >= 0.5 for x in v)}개 (226문항)")
hi_q = [q for q in TEST if SIM[q] >= 0.5]; print(f" 시험 반 중 0.5 이상 {len(hi_q)}개")
if hi_q:
    rest = [q for q in TEST if q not in hi_q]; print(f" 그 질문을 뺀 시험 반(n={len(rest)}): 상대 {mean('상대100','r10',rest):.3f} / v7 {mean('v7(50,T)','r10',rest):.3f}  (판정은 빼지 않은 숫자로)")
art = lambda q: {(META[d]["law"], META[d]["art"]) for d in GOLD[q]}
seen = [q for q in TEST if art(q) & ARTS]; unseen = [q for q in TEST if not (art(q) & ARTS)]
goldarts = set().union(*[art(q) for q in TEST]); print(f" 시험 반 정답 조 {len(goldarts)}개 중 교재를 만든 조 {len(goldarts & ARTS)}개 (색인에 있는 것이라 누출 아님)")
for lab, qs in (("정답 조를 교재에서 본 문항(하나라도)", seen), ("못 본 문항", unseen)):
    if qs:
        dd = pairdiff("v7(50,T)", "상대100", "r10", qs); d, lo, hi = boot(dd) if len(qs) > 1 else (dd[0], dd[0], dd[0])
        print(f"  {lab} n={len(qs)}: 상대 {mean('상대100','r10',qs):.3f} / v7 {mean('v7(50,T)','r10',qs):.3f}  차이 {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")

print("\n==== 8절. 돈과 시간 ====")
S3, S7 = K3["secs"], K7["secs"]; tr = K7["train"]
print(f" 훈련(T3) {S7['T3_train']:.0f}초 (훈련 시계 {tr['train_seconds']}초, 교재 {tr['counts']['total']}개 중 본 글 {tr['queries_seen']}개), 이번 실행 전체 {K7['meta'].get('seconds_total', sum(S7.values())):.0f}초" if False else f" 훈련(T3) {S7['T3_train']:.0f}초 (훈련 시계 {tr['train_seconds']}초, 교재 {tr['counts']['total']}개 중 본 글 {tr['queries_seen']}개), T1~T5 합 {sum(S7.values()):.0f}초 = {sum(S7.values())/3600:.2f}시간")
print(" 비용: CHANGELOG 기록 3.85시간 × 0.845달러 ≈ 3.25달러. 교재 만든 Kaggle 시간은 기록이 없다(무료).")
n_top = sum(len(SRC[q]["q"][:100]) for q in QS); n_all = sum(len(v) for v in RT.values()); n_all3 = sum(len(v) for v in RA.values())
print(f" 재순위 문서 수: 상위 100 {n_top}개, 전체 {n_all}개(단계 3 {n_all3}개)")
print(f"  상위 100: 단계 3(기본) {S3['S4_rr8_base']:.0f}초 → {n_top/S3['S4_rr8_base']:.2f}문서/초,  v7(가르친) {S7['T4_rr_top100']:.0f}초 → {n_top/S7['T4_rr_top100']:.2f}문서/초")
print(f"  나머지 {n_all-n_top}개: 단계 3 {S3['S7_rr8_rest']:.0f}초 → {(n_all3-n_top)/S3['S7_rr8_rest']:.2f}문서/초,  v7 {S7['T5_rr_rest']:.0f}초 → {(n_all-n_top)/S7['T5_rr_rest']:.2f}문서/초")
print(f"  질문 1개당 상위 100 재순위: 단계 3 {S3['S4_rr8_base']/226:.1f}초, v7 {S7['T4_rr_top100']/226:.1f}초 (같은 GPU·같은 모델이면 비슷해야 한다. 시계는 인스턴스 상태에 따라 흔들린다)")
