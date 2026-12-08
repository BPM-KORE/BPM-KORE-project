"""4차 추가 분석 (2026-11-28 밤, 사후 확인, 판정 아님). GPU 없음, 원본은 읽기만.
1) AI판과 사람판 틈의 원인: 질문이 정답 조문과 낱말(글자 2-gram)을 얼마나 나누나, 그것이 점수와 어떻게 이어지나.
2) 사람 질문 시험 반 84: 법 단위로 묶은 부트스트랩 구간(민감도).
3) 후보 밖 실패 47개의 자동 특징: 정답 조문 수, 큰 기본법 여부, 질문-조문 겹침, 상위 100 안 순위."""
import json, csv, re, random, numpy as np, os, collections
B = os.environ.get("KORE_DIR", "KORE_brev"); OUT = os.environ.get("OUT", "out"); os.makedirs(OUT, exist_ok=True)
K3 = json.load(open(f"{B}/results/20261121_1300/result_k3.json", encoding="utf-8"))
K7 = json.load(open(f"{B}/results/latest_v7_backup_2026-11-27/result_k7.json", encoding="utf-8"))
KH = json.load(open(f"{B}/results/latest/result_k7h.json", encoding="utf-8"))
KB = json.load(open(f"{B}/_session/secret/koblex_rebuilt.json", encoding="utf-8")); KBD = {o["kid"]: o for o in KB}
SPLIT = json.load(open(f"{B}/_session/secret/koblex_split.json", encoding="utf-8"))
KEY = json.load(open(f"{B}/human/key_비공개.json", encoding="utf-8")); H2K = {h["hid"]: h["kid"] for h in KEY}; HW = {h["hid"]: h["writer"] for h in KEY}
HQ = {}
for fn in ("in/writerB_최종.csv", "in/writerC_최종.csv"):
    for r in csv.DictReader(open(fn, encoding="utf-8-sig")): HQ[r["번호"].strip()] = r["내 질문"].strip()
DOCS, HIER, seen = [], [], {}
for l in open(f"{B}/_session/ext/KoBLEX/experiments/source/statute.jsonl", encoding="utf-8"):
    if l.strip():
        r = json.loads(l); t = r["hierarchy"] + r["content"]
        if t not in seen: seen[t] = len(DOCS); DOCS.append(t); HIER.append(r["hierarchy"])
law = lambda u: (re.match(r"^(.*?)\s\d+조", HIER[u] + " ") or re.match(r"(.*)", HIER[u])).group(1)
BIG = {"민법", "형법", "형사소송법", "상법", "공직선거법"}
G = {o["kid"]: o["gold_uid"] for o in KB}
S, A, T = K3["src"]["klay"], K3["rr8"]["klay"], K7["rr8T"]["klay"]
HS, HA, HT = KH["src"]["khum"], KH["rr8"]["khum"], KH["rr8T"]["khum"]
def ranked(src, sc, q, d):
    c = list(src[q]["q"][:d]); pos = {x: n for n, x in enumerate(c)}; return sorted(c, key=lambda x: (-sc[q][str(x)], pos[x]))
r10 = lambda rk, g: len(set(g) & set(rk[:10])) / len(g)
clean = lambda s: re.sub(r"[^가-힣A-Za-z0-9]", "", s)
def bigr(s): s = clean(s); return {s[i:i + 2] for i in range(len(s) - 1)}
def overlap(q, gold):  # 질문의 글자 2-gram 중 정답 조문 본문에 나오는 비율
    qb = bigr(q); gb = set().union(*[bigr(DOCS[u][len(HIER[u]):]) for u in gold]) if gold else set()
    return len(qb & gb) / len(qb) if qb else 0.0
def boot(d, seed=0, n=5000):
    rng = random.Random(seed); m = len(d); bs = sorted(sum(d[rng.randrange(m)] for _ in d) / m for _ in range(n))
    return sum(d) / m, bs[int(n * .025)], bs[int(n * .975) - 1]
rep = []
def P(s): print(s); rep.append(s)

# 1. 틈의 원인
HT84 = sorted(h for h in HS if SPLIT[H2K[h]] == "test")
rows = []
for h in HT84:
    k = H2K[h]; g = G[k]
    rows.append(dict(h=h, k=k, w=HW[h], ov_ai=overlap(KBD[k]["lay"], g), ov_hu=overlap(HQ[h], g), ov_exp=overlap(KBD[k]["exp"], g),
                     len_ai=len(KBD[k]["lay"]), len_hu=len(HQ[h]),
                     ai=r10(ranked(S, T, k, 50), g), hu=r10(ranked(HS, HT, h, 50), g),
                     ai_o=r10(ranked(S, A, k, 100), g), hu_o=r10(ranked(HS, HA, h, 100), g)))
P("== 1. AI판과 사람판의 틈 (사람 질문 시험 반 84, 같은 문항)")
P(f"   질문 글자 2-gram 중 정답 조문에 나오는 비율 평균: 전문가 질문 {np.mean([r['ov_exp'] for r in rows]):.3f}, AI 일반인판 {np.mean([r['ov_ai'] for r in rows]):.3f}, 사람 질문 {np.mean([r['ov_hu'] for r in rows]):.3f}")
d = [r["ov_ai"] - r["ov_hu"] for r in rows]; m, lo, hi = boot(d)
P(f"   AI판 − 사람판 겹침 차이 {m:+.3f} [{lo:+.3f}, {hi:+.3f}], AI판이 더 많이 겹치는 문항 {sum(x>0 for x in d)}/84")
P(f"   질문 길이(글자) 평균: AI판 {np.mean([r['len_ai'] for r in rows]):.1f}, 사람 {np.mean([r['len_hu'] for r in rows]):.1f}")
from scipy.stats import spearmanr
dov = [r["ov_ai"] - r["ov_hu"] for r in rows]; dsc = [r["ai"] - r["hu"] for r in rows]
rho, p = spearmanr(dov, dsc); P(f"   겹침이 줄어든 만큼 v7 점수가 떨어졌나: 스피어만 rho {rho:.2f} (p={p:.3f})")
rho2, p2 = spearmanr([r["ov_hu"] for r in rows], [r["hu"] for r in rows]); P(f"   사람 질문만: 겹침과 v7 점수 rho {rho2:.2f} (p={p2:.3f})")
q = np.quantile([r["ov_hu"] for r in rows], [1/3, 2/3])
for lab, f in (("겹침 낮음", lambda r: r["ov_hu"] <= q[0]), ("중간", lambda r: q[0] < r["ov_hu"] <= q[1]), ("높음", lambda r: r["ov_hu"] > q[1])):
    rr = [r for r in rows if f(r)]
    P(f"   사람 질문 겹침 {lab} n={len(rr)}: v7 {np.mean([r['hu'] for r in rr]):.3f}, 상대 {np.mean([r['hu_o'] for r in rr]):.3f}, 차이 {np.mean([r['hu']-r['hu_o'] for r in rr]):+.3f}")
with open(f"{OUT}/틈_문항별.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["번호", "문항", "작성자", "겹침_전문가", "겹침_AI판", "겹침_사람", "v7_AI판", "v7_사람", "상대_AI판", "상대_사람"])
    for r in rows: w.writerow([r["h"], r["k"], r["w"], f"{r['ov_exp']:.3f}", f"{r['ov_ai']:.3f}", f"{r['ov_hu']:.3f}", r["ai"], r["hu"], r["ai_o"], r["hu_o"]])

# 2. 법 단위 묶음 구간 (사람 질문 시험 반 84)
diff = {r["h"]: r["hu"] - r["hu_o"] for r in rows}
cl = collections.defaultdict(list)
for r in rows: cl[law(G[r["k"]][0])].append(diff[r["h"]])
keys = sorted(cl); rng = random.Random(0); bs = []
for _ in range(5000):
    s = [x for k in (keys[rng.randrange(len(keys))] for _ in keys) for x in cl[k]]; bs.append(sum(s) / len(s))
bs.sort(); P(f"\n== 2. 사람 질문 시험 반 84, 법 단위(첫 정답 조문의 법 {len(keys)}개) 묶음 구간: {np.mean(list(diff.values())):+.3f} [{bs[125]:+.3f}, {bs[4874]:+.3f}]")
big = [r for r in rows if any(law(u) in BIG for u in G[r["k"]])]; small = [r for r in rows if r not in big]
for lab, rr in (("큰 기본법 5개에 정답", big), ("그 밖", small)):
    m, lo, hi = boot([diff[r["h"]] for r in rr]); P(f"   {lab} n={len(rr)}: 상대 {np.mean([r['hu_o'] for r in rr]):.3f} / v7 {np.mean([r['hu'] for r in rr]):.3f}, 차이 {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

# 3. 후보 밖 실패 47개의 자동 특징 (AI판 시험 반, 깊이 50)
TEST = sorted(q for q in S if SPLIT[q] == "test"); miss, hit = [], []
for k in TEST:
    rT = ranked(S, T, k, 50); top100 = list(S[k]["q"][:100])
    for u in G[k]:
        feat = dict(k=k, u=u, hops=len(G[k]), big=law(u) in BIG, ov=overlap(KBD[k]["lay"], [u]), emb=(top100.index(u) + 1) if u in top100 else None, law=law(u))
        (miss if u not in rT else hit).append(feat)
P(f"\n== 3. 후보 밖 실패 {len(miss)}개 대 후보 안 정답 {len(hit)}개 (AI판 시험 반, 깊이 50)")
for lab, rr in (("후보 밖", miss), ("후보 안", hit)):
    P(f"   {lab}: 정답 조문 3개짜리 문항 비율 {np.mean([r['hops']==3 for r in rr]):.2f}, 큰 기본법 비율 {np.mean([r['big'] for r in rr]):.2f}, 질문-조문 겹침 평균 {np.mean([r['ov'] for r in rr]):.3f}")
e = [r["emb"] for r in miss]
P(f"   후보 밖 47개의 임베딩 순위: 51~100위 {sum(1 for x in e if x)}개(깊이 100이면 후보에 듦), 100위 밖 {sum(1 for x in e if not x)}개")
P(f"   후보 밖 실패가 많은 법: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(r['law'] for r in miss).most_common(6)))
with open(f"{OUT}/후보밖실패_자동특징.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["문항", "정답 조문", "법", "문항의 정답 조문 수", "큰 기본법", "질문-조문 겹침", "임베딩 순위(100위 안)"])
    for r in miss: w.writerow([r["k"], HIER[r["u"]], r["law"], r["hops"], "○" if r["big"] else "", f"{r['ov']:.3f}", r["emb"] or "100밖"])
open(f"{OUT}/4차분석_출력.txt", "w", encoding="utf-8").write("\n".join(rep) + "\n")
