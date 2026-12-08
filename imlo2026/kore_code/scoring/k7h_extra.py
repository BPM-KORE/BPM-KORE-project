"""사람 질문 독립 재계산 + 참고 숫자 (추가3 3·4절, 추가4 6절). score_k7h.py 코드를 가져다 쓰지 않는다.
사용: python3 k7h_extra.py <result_k3.json> <처음 받은 result_k7.json> <result_k7h.json> <khum.json>
정답·나눈 표·키는 /home/claude/work/secret 에서 읽는다. 질문 본문은 출력하지 않는다."""
import os
import sys, json, random, statistics as st
W = os.path.join(os.environ.get("KORE_WORK", "work"), "secret")
load = lambda p: json.load(open(p, encoding="utf-8"))
K3, K7, KH, Q = (load(p) for p in sys.argv[1:5])
REB = load(f"{W}/koblex_rebuilt.json"); GOLD = {o["kid"]: {int(x) for x in o["gold_uid"]} for o in REB}; LAY = {o["kid"]: o["lay"] for o in REB}
SPLIT = load(f"{W}/koblex_split.json"); KEY = {h["hid"]: h for h in load(f"{W}/key_비공개.json")}
HS, HA, HT = KH["src"]["khum"], KH["rr8"]["khum"], KH["rr8T"]["khum"]
AS, AA, AT = K3["src"]["klay"], K3["rr8"]["klay"], K7["rr8T"]["klay"]


def score(cands, scores, depth, gold):
    c = [int(x) for x in cands[:depth]]
    top = [d for _, _, d in sorted((-scores[str(d)], i, d) for i, d in enumerate(c))][:10]
    r10 = len(gold.intersection(top)) / len(gold)
    mrr = next((1 / n for n, d in enumerate(top, 1) if d in gold), 0.0)
    return {"r10": r10, "mrr": mrr}


def pair(src, ra, rt, key, kid):
    g = GOLD[kid]
    return score(src[key]["q"], ra[key], 100, g), score(src[key]["q"], rt[key], 50, g)


H = {h: pair(HS, HA, HT, h, KEY[h]["kid"]) for h in sorted(HS)}
AI = {h: pair(AS, AA, AT, KEY[h]["kid"], KEY[h]["kid"]) for h in H}


def line(label, ids, table=H, m="r10"):
    if not ids:
        print(f"  {label}: 없음"); return
    d = [table[h][1][m] - table[h][0][m] for h in ids]; n = len(d); rng = random.Random(0)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(5000))
    lo, hi = bs[125], bs[4874]
    v = "이김" if lo > 0 else "짐" if hi < 0 else "판단 불가"
    b = sum(table[h][0][m] for h in ids) / n; a = sum(table[h][1][m] for h in ids) / n
    print(f"  {label} n={n} [{m}]: 상대 {b:.3f} / v7 {a:.3f}  차이 {sum(d)/n:+.3f} [{lo:+.3f}, {hi:+.3f}]  높/낮 {sum(x > 0 for x in d)}/{sum(x < 0 for x in d)}" + (f"  → {v}" if m == "r10" else ""))


ids = list(H); test = [h for h in ids if SPLIT[KEY[h]["kid"]] == "test"]; dev = [h for h in ids if SPLIT[KEY[h]["kid"]] == "dev"]
print(f"받은 질문 {len(Q)} / 점수 있는 질문 {len(ids)} / 시험 반 {len(test)} / 연습 반 {len(dev)}")
assert set(Q) == set(ids), "khum.json과 점수가 있는 번호가 다르다"
print("== 주 판정(독립 재계산)"); line("시험 반", test)
print("== 참고")
line("시험 반", test, m="mrr")
for lab, s in (("연습 반", dev), ("전체", ids)):
    line(lab, s); line(lab, s, m="mrr")
for w in ("writerB", "writerC"):
    line(f"{w} 시험 반", [h for h in test if KEY[h]["writer"] == w]); line(f"{w} 전체", [h for h in ids if KEY[h]["writer"] == w])
odd = ["H025", "H026", "H027", "H029"]
print("== H025·026·027·029 (추가4 6절):", {h: ("시험" if h in test else "연습" if h in dev else "없음") for h in odd})
line("시험 반에서 이 4개를 뺀 경우", [h for h in test if h not in odd])
print("== 같은 문항: AI 일반인판 vs 사람판 (상위10 정답비율 평균)")
for lab, s in (("시험 반", test), ("전체", ids)):
    for i, nm in ((0, "상대"), (1, "v7")):
        print(f"  {lab} n={len(s)} {nm}: AI판 {st.mean(AI[h][i]['r10'] for h in s):.3f} / 사람판 {st.mean(H[h][i]['r10'] for h in s):.3f}")
line("AI 일반인판, 같은 시험 문항", test, table=AI)
gram = lambda t: {t[i:i + 3] for i in range(len(t) - 2)}
print("== 같은 문항 AI 일반인판과 사람판의 글자 3-gram 자카드")
for lab, s in (("전체", ids), ("시험 반", test)):
    j = []
    for h in s:
        a, b = gram(" ".join(LAY[KEY[h]["kid"]].split())), gram(Q[h])
        j.append(len(a & b) / len(a | b))
    print(f"  {lab}: 평균 {st.mean(j):.3f}  중앙값 {st.median(j):.3f}  최대 {max(j):.3f}")
print("== 질문 길이(글자, 공백 포함) 평균: 쓴 순서 앞 절반 / 뒤 절반")
for w, base in (("writerB", 0), ("writerC", 60)):
    half = [[len(Q[f"H{i:03d}"]) for i in range(base + o + 1, base + o + 31) if f"H{i:03d}" in Q] for o in (0, 30)]
    print(f"  {w}: {st.mean(half[0]):.1f} / {st.mean(half[1]):.1f}")
