"""IMLO 점수 올리기 재료 만들기 (2026-11-28 밤). 원본은 읽기만 한다. GPU 없음.
만드는 것: 짝비교후보.csv, 개정점검20.csv, 현장피드백10_보여줄것.csv + 현장피드백10_정답키.csv, 실패유형_2인분류.csv, 재료_숫자.txt"""
import json, csv, re, hashlib, random, numpy as np, os, urllib.parse
B = os.environ.get("KORE_DIR", "KORE_brev"); OUT = os.environ.get("OUT", "out"); os.makedirs(OUT, exist_ok=True)
K3 = json.load(open(f"{B}/results/20261121_1300/result_k3.json", encoding="utf-8"))
K7 = json.load(open(f"{B}/results/latest_v7_backup_2026-11-27/result_k7.json", encoding="utf-8"))
KH = json.load(open(f"{B}/results/latest/result_k7h.json", encoding="utf-8"))
KB = json.load(open(f"{B}/_session/secret/koblex_rebuilt.json", encoding="utf-8")); KBD = {o["kid"]: o for o in KB}
SPLIT = json.load(open(f"{B}/_session/secret/koblex_split.json", encoding="utf-8"))
KEY = json.load(open(f"{B}/human/key_비공개.json", encoding="utf-8")); H2K = {h["hid"]: h["kid"] for h in KEY}; HW = {h["hid"]: h["writer"] for h in KEY}
HQ = {}
for fn in ("writerB_최종_H001-H060_2026-11-27.csv", "writerC_최종_H061-H120_2026-11-27.csv"):
    pass
# 사람 질문 글: 프로젝트에 저장된 최종 CSV를 세션에 따로 받아 둔 것을 읽는다
for fn in ("in/writerB_최종.csv", "in/writerC_최종.csv"):
    for r in csv.DictReader(open(fn, encoding="utf-8-sig")):
        k = [c for c in r if "번호" in c][0]; q = [c for c in r if "질문" in c][0]
        HQ[r[k].strip()] = r[q].strip()
# 말뭉치(작업 코드와 같은 방식으로 uid를 다시 만든다)
DOCS, HIER, seen = [], [], {}
for l in open(f"{B}/_session/ext/KoBLEX/experiments/source/statute.jsonl", encoding="utf-8"):
    if l.strip():
        r = json.loads(l); t = r["hierarchy"] + r["content"]
        if t not in seen: seen[t] = len(DOCS); DOCS.append(t); HIER.append(r["hierarchy"])
sha = hashlib.sha256("\n".join(DOCS).encode("utf-8")).hexdigest()
assert sha == K3["meta"]["doc_sha256"], "말뭉치 해시가 실행 기록과 다르다"
G = {o["kid"]: o["gold_uid"] for o in KB}
S, A, T = K3["src"]["klay"], K3["rr8"]["klay"], K7["rr8T"]["klay"]
HS, HA, HT = KH["src"]["khum"], KH["rr8"]["khum"], KH["rr8T"]["khum"]
def ranked(src, sc, q, d):
    c = list(src[q]["q"][:d]); pos = {x: n for n, x in enumerate(c)}; return sorted(c, key=lambda x: (-sc[q][str(x)], pos[x]))
r10 = lambda rk, g: len(set(g) & set(rk[:10])) / len(g)
def rk_of(rk, g): return ",".join(str(rk.index(u) + 1) if u in rk else "밖" for u in g)
notes = []
def N(s): print(s); notes.append(s)
N(f"말뭉치 다시 만듦: 문서 {len(DOCS)}개, sha256 {sha[:16]} (실행 기록과 같음)")

# 1. 짝 비교 후보 (사람 질문 시험 반 84)
HT84 = sorted(h for h in HS if SPLIT[H2K[h]] == "test")
rows = []
for h in HT84:
    k = H2K[h]; g = G[k]
    lv = ranked(S, T, k, 50); lo = ranked(S, A, k, 100); hv = ranked(HS, HT, h, 50); ho = ranked(HS, HA, h, 100)
    rows.append(dict(번호=h, 작성자=HW[h], 문항=k, AI일반인판=KBD[k]["lay"], 사람질문=HQ.get(h, "(글 없음)"), 정답조문=" / ".join(KBD[k]["gold_hier"]),
                     AI판_v7=round(r10(lv, g), 3), 사람판_v7=round(r10(hv, g), 3), AI판_상대=round(r10(lo, g), 3), 사람판_상대=round(r10(ho, g), 3),
                     AI판_v7_정답순위=rk_of(lv, g), 사람판_v7_정답순위=rk_of(hv, g)))
for r in rows: r["떨어진폭_v7"] = round(r["AI판_v7"] - r["사람판_v7"], 3)
rows.sort(key=lambda r: -r["떨어진폭_v7"])
with open(f"{OUT}/짝비교후보_84.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["보고서에_쓸까(writerA)"]); w.writeheader(); [w.writerow(r) for r in rows]
drop = sum(1 for r in rows if r["떨어진폭_v7"] > 0); same = sum(1 for r in rows if r["떨어진폭_v7"] == 0); up = sum(1 for r in rows if r["떨어진폭_v7"] < 0)
N(f"짝 비교 84: v7 기준 사람판이 AI판보다 낮은 문항 {drop}, 같은 문항 {same}, 높은 문항 {up}. 평균 AI판 {np.mean([r['AI판_v7'] for r in rows]):.3f} → 사람판 {np.mean([r['사람판_v7'] for r in rows]):.3f}")
N(f"   AI판에서 정답을 다 찾았는데(1.0) 사람판에서 하나도 못 찾은(0.0) 문항: {sum(1 for r in rows if r['AI판_v7']==1 and r['사람판_v7']==0)}개")

# 2. 개정 점검 20 (시험 반 정답 문서에서 무작위)
pool = sorted({(u, h) for o in KB if SPLIT[o["kid"]] == "test" for u, h in zip(o["gold_uid"], o["gold_hier"])})
pick = [pool[i] for i in sorted(np.random.default_rng(20261128).choice(len(pool), 20, replace=False))]
with open(f"{OUT}/개정점검20.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["번호", "조문(KoBLEX 표기)", "KoBLEX 조문 앞 150자", "찾아볼 곳(국가법령정보센터)", "지금 조문과 같나(○/×/삭제됨)", "다르면 언제 개정됐나", "메모"])
    for i, (u, h) in enumerate(pick, 1):
        m = re.match(r"(.+?)\s(\d+)조(?:\s(\d+)(?=\s))?", h); law = m.group(1) if m else h
        art = f"제{m.group(2)}조" + (f"의{m.group(3)}" if m and m.group(3) else "") if m else ""
        url = "https://www.law.go.kr/법령/" + urllib.parse.quote(law) + ("/" + urllib.parse.quote(art) if art else "")
        w.writerow([f"R{i:02d}", h, DOCS[u][len(HIER[u]):][:150].replace("\n", " "), url, "", "", ""])
N(f"개정 점검: 시험 반 정답 문서 {len(pool)}개 중 numpy default_rng(20261128)로 20개")

# 3. 현장 피드백 10 (사람 질문 시험 반에서 무작위, v7 상위 10 목록)
fb = sorted(np.random.default_rng(1128).choice(HT84, 10, replace=False).tolist())
with open(f"{OUT}/현장피드백10_보여줄것.csv", "w", encoding="utf-8-sig", newline="") as f, open(f"{OUT}/현장피드백10_정답키_보여주지말것.csv", "w", encoding="utf-8-sig", newline="") as g2:
    w = csv.writer(f); wk = csv.writer(g2)
    w.writerow(["번호", "질문", "순위", "조문", "조문 앞 120자", "이 조문이 질문에 도움이 되나(○/△/×)"])
    wk.writerow(["번호", "질문id", "정답 조문", "v7 상위 10 안 정답 순위"])
    for i, h in enumerate(fb, 1):
        rk = ranked(HS, HT, h, 50)[:10]
        for n, u in enumerate(rk, 1):
            w.writerow([f"P{i:02d}", HQ.get(h, "") if n == 1 else "", n, HIER[u], DOCS[u][len(HIER[u]):][:120].replace("\n", " "), ""])
        w.writerow([f"P{i:02d}", "이 질문의 목록 전체 쓸모(1~5)", "", "", "", ""])
        wk.writerow([f"P{i:02d}", h, " / ".join(KBD[H2K[h]]["gold_hier"]), rk_of(rk, G[H2K[h]])])
N(f"현장 피드백: 사람 질문 시험 반 84개 중 default_rng(1128)로 10개 {fb}")

# 4. 실패 유형 2인 분류 표 (앞서 만든 표에 두 칸)
src = list(csv.reader(open("out/실패유형_검수표.csv", encoding="utf-8-sig")))
with open(f"{OUT}/실패유형_2인분류.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(src[0][:9] + ["유형_첫째사람", "유형_둘째사람", "합의한 유형", "사용자 피해", "화면에서 막는 법", "메모"])
    for r in src[1:]: w.writerow(r[:9] + ["", "", "", "", "", ""])
open(f"{OUT}/재료_숫자.txt", "w", encoding="utf-8").write("\n".join(notes) + "\n")
