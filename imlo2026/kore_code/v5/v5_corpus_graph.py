"""KoBLEX 말뭉치 구조와 조문 사이 인용 연결을 뽑는다(정답은 안 쓴다). v5의 '조문 따라가기' 재료.
출력: v5/corpus_meta.json(문서별 법 이름·조 번호), v5/cite_graph.json(문서 → 인용하는 조문의 문서들), 통계는 화면에."""
import os
import json, re, collections, statistics as st
rows = [json.loads(l) for l in open(os.path.join(os.environ.get("KORE_KOBLEX_SRC", "KoBLEX/experiments/source"), "statute.jsonl"), encoding="utf-8") if l.strip()]
seen, DOCS, META = {}, [], []
ART = re.compile(r"^(.*?)\s(\d+)조(?:\s+(\d+))?\s")       # "상법 814조  제목 1항", "식품위생법 47조 2 제목 7항"
for r in rows:
    t = r["hierarchy"] + r["content"]
    if t in seen:
        continue
    seen[t] = len(DOCS); DOCS.append(t)
    h = r["hierarchy"] + " "
    m = ART.match(h)
    law, art, sub = (m.group(1), int(m.group(2)), int(m.group(3) or 0)) if m else (None, None, 0)
    META.append({"law": law, "art": art, "sub": sub, "index": r["index"], "hier": r["hierarchy"], "len": len(r["content"])})
ND = len(DOCS)
print("문서", ND, "법 이름을 못 읽은 문서", sum(1 for m in META if m["law"] is None))
laws = collections.Counter(m["law"] for m in META if m["law"])
print("법 수", len(laws), "가장 큰 법 5개", laws.most_common(5))
print("법당 문서 수 중앙값", st.median(laws.values()), "시행령·시행규칙 수", sum(1 for l in laws if "시행령" in l), sum(1 for l in laws if "시행규칙" in l))
lens = sorted(m["len"] for m in META)
print("본문 길이 분위 10/50/90/99", [lens[int(len(lens) * p)] for p in (0.1, 0.5, 0.9, 0.99)])
# 조 단위 색인: (법, 조, 가지번호) → 문서들
art_docs = collections.defaultdict(list)
for i, m in enumerate(META):
    if m["law"]:
        art_docs[(m["law"], m["art"], m["sub"])].append(i)
print("조 수", len(art_docs), "조당 문서(항) 수 평균", round(ND / len(art_docs), 2))
# 인용: 「법명」 제N조(의M) / 법 제N조(시행령→모법) / 영 제N조(시행규칙→시행령) / 제N조(같은 법)
REF = re.compile(r"(?:「([^」]{2,60})」\s*|(법|영|같은 법|동법)\s*)?제(\d+)조(?:의(\d+))?")
def parent(law, kind):
    base = re.sub(r"\s*시행(령|규칙)$", "", law)
    if kind == "법" or kind in ("같은 법", "동법"):
        return base if law != base else law
    if kind == "영":
        return base + " 시행령"
    return law
graph, kinds = {}, collections.Counter()
for i, m in enumerate(META):
    if not m["law"]:
        continue
    body = DOCS[i][len(m["hier"]):]
    out = set()
    for q, kind, a, s in REF.findall(body):
        a, s = int(a), int(s or 0)
        if q:
            tl, k = q.strip(), "다른 법(이름)"
        elif kind:
            tl, k = parent(m["law"], kind), "모법·시행령"
        else:
            tl, k = m["law"], "같은 법"
        if tl == m["law"] and a == m["art"] and s == m["sub"]:
            continue                                   # 자기 조문(조 제목 줄의 '제N조')
        key = (tl, a, s)
        if key in art_docs:
            out.add(key); kinds[k if tl != m["law"] or k != "다른 법(이름)" else "같은 법"] += 1
        else:
            kinds["말뭉치에 없음"] += 1
    if out:
        graph[i] = sorted(out)
deg = [len(v) for v in graph.values()]
print("인용이 하나라도 풀린 문서", len(graph), f"({len(graph) / ND:.1%})", "문서당 인용 조 수 평균", round(st.mean(deg), 2), "중앙값", st.median(deg))
print("인용 종류", dict(kinds))
tgt_docs = [sum(len(art_docs[k]) for k in v) for v in graph.values()]
print("인용한 조를 문서(항)로 펼치면 문서당 평균", round(st.mean(tgt_docs), 1), "중앙값", st.median(tgt_docs), "90분위", sorted(tgt_docs)[int(len(tgt_docs) * 0.9)])
json.dump(META, open("v5/corpus_meta.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump({str(i): [list(k) for k in v] for i, v in graph.items()}, open("v5/cite_graph.json", "w", encoding="utf-8"), ensure_ascii=False)
