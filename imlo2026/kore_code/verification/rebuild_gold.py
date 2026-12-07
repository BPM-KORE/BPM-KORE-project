"""KoBLEX 공개 파일과 job의 질문 묶음으로 정답 대응표를 다시 만든다(세션 파일이 사라졌을 때).
규칙은 사전 지정 2절: '행 이름+본문'이 같은 글이면 정답. 글이 다르면 행 이름이 같고 한쪽이 다른 쪽의 앞부분이면 같은 것."""
import json, re, hashlib, collections, sys
import os
KB = os.environ.get("KORE_KOBLEX_SRC", "KoBLEX/experiments/source")
rows = [json.loads(l) for l in open(f"{KB}/statute.jsonl", encoding="utf-8") if l.strip()]
DOCS = list(dict.fromkeys(r["hierarchy"] + r["content"] for r in rows))
pos = {d: i for i, d in enumerate(DOCS)}
byh = collections.defaultdict(list)
for r in rows:
    byh[r["hierarchy"]].append(r["content"])
print("rows", len(rows), "docs", len(DOCS), "sha", hashlib.sha256("\n".join(DOCS).encode()).hexdigest()[:16])
KQ = [json.loads(l) for l in open(f"{KB}/koblex.jsonl", encoding="utf-8") if l.strip()]
Q = json.load(open("secret/qsets_from_job.json", encoding="utf-8"))
norm = lambda t: re.sub(r"\s+", "", t)
kexp = {x["qid"]: x["text"] for x in Q["kexp"]}
klay = {x["qid"]: x["text"] for x in Q["klay"]}
# kexp 글 = 배경 + 질문 → KoBLEX 행과 맞춘다
sig = {}
for n, k in enumerate(KQ):
    sig.setdefault(norm(k["background"] + k["question"]), []).append(n)
key, how = [], collections.Counter()
used = set()
for qid, t in kexp.items():
    c = sig.get(norm(t))
    if not c:
        c = [n for n, k in enumerate(KQ) if norm(k["question"]) in norm(t) and norm(k["background"])[:40] in norm(t)]
        how["느슨"] += 1
    else:
        how["정확"] += 1
    assert len(c) == 1, (qid, c)
    assert c[0] not in used; used.add(c[0])
    key.append((qid, c[0]))
print("질문 맞추기", dict(how), "파일 순서 그대로인가:", all(int(q[1:]) - 1 == n for q, n in key))
out, stat = [], collections.Counter()
for qid, n in key:
    k = KQ[n]; gold = []
    for c in k["contexts"]:
        t = c["hierarchy"] + c["content"]
        if t in pos:
            gold.append(pos[t]); stat["같은 글"] += 1; continue
        cand = sorted(set(x for x in byh.get(c["hierarchy"], []) if x.startswith(c["content"]) or c["content"].startswith(x)))
        if len(cand) == 1:
            gold.append(pos[c["hierarchy"] + cand[0]]); stat["앞부분 일치"] += 1
        elif len(byh.get(c["hierarchy"], [])) == 1:
            gold.append(pos[c["hierarchy"] + byh[c["hierarchy"]][0]]); stat["행 이름 하나"] += 1
        else:
            stat["못 맞춤"] += 1; print("못 맞춤", qid, c["hierarchy"], len(byh.get(c["hierarchy"], [])), len(cand))
    out.append({"kid": qid, "koblex_id": k["id"], "koblex_row": n, "n_hops": k["n_hops"], "gold_uid": sorted(set(gold)),
                "gold_hier": [c["hierarchy"] for c in k["contexts"]], "lay": klay[qid], "exp": kexp[qid]})
print("정답 맞추기", dict(stat))
print("정답 조문 수 분포", sorted(collections.Counter(len(o["gold_uid"]) for o in out).items()))
print("n_hops 분포", sorted(collections.Counter(o["n_hops"] for o in out).items()))
json.dump(out, open("secret/koblex_rebuilt.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
