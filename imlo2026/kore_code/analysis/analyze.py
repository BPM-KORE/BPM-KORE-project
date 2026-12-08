"""IMLO 보완 분석 (2026-11-28, 사후 확인. 사전 지정 판정이 아니다).
1) 같은 깊이 비교: 가르친 점수 대 기본 점수를 같은 후보(깊이 50, 깊이 100)에서 비교. 시험 반 113, 사람 질문 시험 반 84.
2) 실패 유형 검수표: 깊이 50 시험 반, 기본 점수 → 가르친 점수에서 나아진/나빠진 정답, 끝까지 못 찾은 정답.
3) 일반인판 20문항 뜻 보존 검수표.
원본 파일은 읽기만 한다."""
import json, csv, random, numpy as np, os
B = os.environ.get("KORE_DIR", "KORE_brev"); OUT = os.environ.get("OUT", "out"); os.makedirs(OUT, exist_ok=True)
K3 = json.load(open(f"{B}/results/20261121_1300/result_k3.json", encoding="utf-8"))
K7 = json.load(open(f"{B}/results/latest_v7_backup_2026-11-27/result_k7.json", encoding="utf-8"))
KH = json.load(open(f"{B}/results/latest/result_k7h.json", encoding="utf-8"))
KB = json.load(open(f"{B}/_session/secret/koblex_rebuilt.json", encoding="utf-8"))
SPLIT = json.load(open(f"{B}/_session/secret/koblex_split.json", encoding="utf-8"))
KEY = json.load(open(f"{B}/human/key_비공개.json", encoding="utf-8"))
G = {o["kid"]: o["gold_uid"] for o in KB}; KBD = {o["kid"]: o for o in KB}
HIER = {}
for o in KB:
    for u, h in zip(o["gold_uid"], o["gold_hier"]): HIER[u] = h
S, A, T = K3["src"]["klay"], K3["rr8"]["klay"], K7["rr8T"]["klay"]
TEST = sorted(q for q in S if SPLIT[q] == "test"); DEV = sorted(q for q in S if SPLIT[q] == "dev")
rep = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); rep.append(s)

def ranked(src, sc, q, depth):
    c = list(src[q]["q"][:depth]); pos = {d: n for n, d in enumerate(c)}
    return sorted(c, key=lambda d: (-sc[q][str(d)], pos[d]))
def met(rk, g):
    g = set(g); first = next((n for n, d in enumerate(rk[:10], 1) if d in g), None)
    return {"r10": len(g & set(rk[:10])) / len(g), "mrr": 1 / first if first else 0.0, "hit10": float(bool(g & set(rk[:10])))}
def boot(d, seed=0, B_=5000):
    rng = random.Random(seed); n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in d) / n for _ in range(B_))
    return sum(d) / n, bs[int(B_ * .025)], bs[int(B_ * .975) - 1], sum(x > 0 for x in d), sum(x < 0 for x in d)

# ---- 1. 같은 깊이 비교 (일반인판 시험 반)
P("== 1. 같은 깊이 비교 (사후 확인, 판정 아님). 짝지은 부트스트랩 5,000번, random.Random(0)")
cfg = {f"{m}{d}": (m, d) for m in "AT" for d in (20, 50, 100)}
def per(qs, src, scA, scT, gold):
    out = {}
    for k, (m, d) in cfg.items():
        sc = scA if m == "A" else scT
        out[k] = {q: met(ranked(src, sc, q, d), gold(q)) for q in qs}
    return out
PT = per(TEST, S, A, T, lambda q: G[q])
for lab, qs, PP in (("시험 반 113(AI 일반인판)", TEST, PT),):
    P(f"-- {lab}")
    for k in ("A20", "A50", "A100", "T20", "T50", "T100"):
        P(f"   {k:5s} 상위10 {np.mean([PP[k][q]['r10'] for q in qs]):.3f}  MRR {np.mean([PP[k][q]['mrr'] for q in qs]):.3f}  Hit@10 {np.mean([PP[k][q]['hit10'] for q in qs]):.3f}")
    for a, b, note in (("T50", "A100", "주 비교(사전 지정): v7 대 가장 센 상대"), ("T50", "A50", "같은 깊이 50: 가르친 대 기본"), ("T100", "A100", "같은 깊이 100: 가르친 대 기본")):
        for m in ("r10", "mrr"):
            d, lo, hi, up, dn = boot([PP[a][q][m] - PP[b][q][m] for q in qs])
            P(f"   {a}−{b} [{m}] {d:+.3f} [{lo:+.3f}, {hi:+.3f}] 높/낮 {up}/{dn}   ({note})")

# ---- 사람 질문 시험 반 84
HS, HA, HT = KH["src"]["khum"], KH["rr8"]["khum"], KH["rr8T"]["khum"]
H2K = {h["hid"]: h["kid"] for h in KEY}; HW = {h["hid"]: h["writer"] for h in KEY}
HTEST = sorted(h for h in HS if h in H2K and SPLIT[H2K[h]] == "test")
PH = per(HTEST, HS, HA, HT, lambda h: G[H2K[h]])
P(f"-- 사람 질문 시험 반 {len(HTEST)}")
for k in ("A50", "A100", "T50", "T100"):
    P(f"   {k:5s} 상위10 {np.mean([PH[k][q]['r10'] for q in HTEST]):.3f}  MRR {np.mean([PH[k][q]['mrr'] for q in HTEST]):.3f}")
for a, b, note in (("T50", "A100", "주 판정(사전 지정)"), ("T50", "A50", "같은 깊이 50"), ("T100", "A100", "같은 깊이 100")):
    for m in ("r10", "mrr"):
        d, lo, hi, up, dn = boot([PH[a][q][m] - PH[b][q][m] for q in HTEST])
        P(f"   {a}−{b} [{m}] {d:+.3f} [{lo:+.3f}, {hi:+.3f}] 높/낮 {up}/{dn}   ({note})")

# ---- 2. 실패 유형 검수표 (깊이 50 시험 반, 기본 → 가르친)
docs = {}
need = set(HIER.values())
with open(f"{B}/_session/ext/KoBLEX/experiments/source/statute.jsonl", encoding="utf-8") as f:
    for l in f:
        o = json.loads(l)
        if o["hierarchy"] in need and o["hierarchy"] not in docs: docs[o["hierarchy"]] = o["content"]
rows = []; cnt = {}
for q in TEST:
    rA = ranked(S, A, q, 50); rT = ranked(S, T, q, 50); rB = ranked(S, A, q, 100)
    for u in G[q]:
        a = rA.index(u) + 1 if u in rA else None; t = rT.index(u) + 1 if u in rT else None; b = rB.index(u) + 1 if u in rB else None
        if a and t and a > 10 and t <= 10: grp = "나아짐"
        elif a and t and a <= 10 and t > 10: grp = "나빠짐"
        elif t is None: grp = "못찾음-후보밖"
        elif t > 10: grp = "못찾음-후보안"
        else: continue
        cnt[grp] = cnt.get(grp, 0) + 1
        h = HIER[u]
        rows.append([grp, q, KBD[q]["lay"], h, (docs.get(h, "") or "")[:200].replace("\n", " "), a or "50밖", t or "50밖", b or "100밖", "", ""])
order = {"나아짐": 0, "나빠짐": 1, "못찾음-후보안": 2, "못찾음-후보밖": 3}
rows.sort(key=lambda r: (order[r[0]], r[1]))
with open(f"{OUT}/실패유형_검수표.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["번호", "묶음", "문항id", "일반인 질문", "정답 조문", "조문 앞 200자", "기본 순위(깊이50)", "v7 순위(깊이50)", "상대 순위(깊이100)", "유형(사람이 씀)", "메모"])
    for i, r in enumerate(rows, 1): w.writerow([f"F{i:03d}"] + r)
P("\n== 2. 실패 유형 검수표 (시험 반 정답 문서 221개, 깊이 50, 기본 점수 → 가르친 점수)")
P("   " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda x: order[x[0]])), f"/ 조문 글을 못 찾은 행 {sum(1 for r in rows if not r[4])}")

# ---- 3. 일반인판 20문항 뜻 보존 검수표
pick = sorted(np.random.default_rng(20261128).choice(TEST, 20, replace=False).tolist())
with open(f"{OUT}/일반인판20_검수표.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["번호", "문항id", "전문가 질문(원문)", "AI 일반인판 질문", "정답 조문", "뜻이 같나(○×)", "정보가 빠졌나(○×)", "정보가 더해졌나(○×)", "메모"])
    for i, q in enumerate(pick, 1): w.writerow([f"L{i:02d}", q, KBD[q]["exp"], KBD[q]["lay"], " / ".join(KBD[q]["gold_hier"]), "", "", "", ""])
P("\n== 3. 일반인판 20문항: numpy default_rng(20261128), 시험 반 113에서 뽑음:", ", ".join(pick))
open(f"{OUT}/분석_출력.txt", "w", encoding="utf-8").write("\n".join(rep) + "\n")
