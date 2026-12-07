"""v5 연습장 씨앗: 시험 문항의 정답 조문과 안 겹치는 조문 창(연속 30개 문서) 120개를 고른다.
KoBLEX가 문항을 만든 방식(연속 조문 창에서 서로 이어지는 조문을 골라 1~3개 조문 문항을 만듦)을 따른다.
시험 정답은 '빼기'에만 쓴다(같은 조에 속한 문서가 든 창은 버림)."""
import os
import json, random, re, collections, math
rows = [json.loads(l) for l in open(os.path.join(os.environ.get("KORE_KOBLEX_SRC", "KoBLEX/experiments/source"), "statute.jsonl"), encoding="utf-8") if l.strip()]
DOCS = list(dict.fromkeys(r["hierarchy"] + r["content"] for r in rows))
META = json.load(open("v5/corpus_meta.json", encoding="utf-8"))
R = json.load(open("secret/koblex_rebuilt.json", encoding="utf-8"))
gold_art = set()
for o in R:
    for u in o["gold_uid"]:
        m = META[u]; gold_art.add((m["law"], m["art"], m["sub"]))
print("시험 정답이 속한 조", len(gold_art))
SENS = re.compile(r"성폭력|성매매|아동|청소년|학대|가정폭력|스토킹|성보호|소년|자살|마약|군형법|전자장치")
by_law = collections.defaultdict(list)
for i, m in enumerate(META):
    by_law[m["law"]].append(i)
ok_doc = lambda i: META[i]["len"] >= 40 and "삭제" not in DOCS[i][len(META[i]["hier"]):][:30]
laws = [l for l, v in by_law.items() if len(v) >= 60 and not SENS.search(l)]
w = [math.sqrt(len(by_law[l])) for l in laws]
rng = random.Random(20261120)
W, used = [], collections.Counter()
tries = 0
while len(W) < 120 and tries < 20000:
    tries += 1
    law = rng.choices(laws, weights=w)[0]
    if used[law] >= 2:
        continue
    ids = by_law[law]
    if any(b - a != 1 for a, b in zip(ids, ids[1:])) and False:
        continue
    st = rng.randrange(0, len(ids) - 30)
    win = ids[st:st + 30]
    if any((META[i]["law"], META[i]["art"], META[i]["sub"]) in gold_art for i in win):
        continue
    if sum(ok_doc(i) for i in win) < 14:
        continue
    if any(set(win) & set(x["uids"]) for x in W):
        continue
    if SENS.search(" ".join(DOCS[i][:200] for i in win)):
        continue
    used[law] += 1
    W.append({"law": law, "uids": win})
hops = [1] * 30 + [2] * 66 + [3] * 24
styles = ["사연"] * 42 + ["짧은 질문"] * 42 + ["오타"] * 22 + ["검색어"] * 14
rng.shuffle(hops); rng.shuffle(styles)
for n, x in enumerate(W):
    x.update(wid="D%03d" % (n + 1), hops=hops[n], style=styles[n])
print("창", len(W), "법 수", len(used), "시도", tries, "법 종류: 시행령", sum("시행령" in x["law"] for x in W), "시행규칙", sum("시행규칙" in x["law"] for x in W))
print("예:", [x["law"] for x in W[:12]])
json.dump(W, open("v5/dev_seeds.json", "w", encoding="utf-8"), ensure_ascii=False)
# 카드 쓰는 에이전트에게 줄 묶음 4개(30개씩). 문서 번호와 글만 준다.
for b in range(4):
    part = W[b * 30:(b + 1) * 30]
    out = [{"wid": x["wid"], "need": x["hops"], "docs": [{"uid": i, "text": DOCS[i][:700]} for i in x["uids"] if META[i]["len"] >= 12]} for x in part]
    json.dump(out, open(f"v5/card_in_{b + 1}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("묶음", b + 1, "글자 수", sum(len(d["text"]) for x in out for d in x["docs"]))
