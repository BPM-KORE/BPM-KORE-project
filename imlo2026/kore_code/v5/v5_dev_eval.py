"""v5 연습장(dev) 기준 숫자: BM25(단계 1 job과 같은 토크나이저·k1·b)로 전문가 글과 일반인 글의 상위 10 정답 비율.
사용: python3 v5_dev_eval.py v5/dev_final.json   (항목: wid, gold, exp, lay)"""
import os
import sys, json, re, random, unicodedata, collections
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
rows = [json.loads(l) for l in open(os.path.join(os.environ.get("KORE_KOBLEX_SRC", "KoBLEX/experiments/source"), "statute.jsonl"), encoding="utf-8") if l.strip()]
DOCS = list(dict.fromkeys(r["hierarchy"] + r["content"] for r in rows)); ND = len(DOCS); DEPTH = 100
_SUF = sorted(("은 는 이 가 을 를 의 에 에서 에게 께 한테 으로 로 와 과 도 만 까지 부터 보다 처럼 이나 나 이며 며 이고 고 "
               "에는 에서는 으로는 로는 과의 와의 에의 이라 라 이란 란 인 이다 였다 이었다 했다 하는 하였다 한 된 되는 되었다 "
               "들 들은 들이 들을").split(), key=len, reverse=True)
_TOK = re.compile(r"[가-힣]+|[A-Za-z0-9]+|[^\W_]+"); _HAN = re.compile(r"^[가-힣]+$")
def ktok(text):
    toks = []
    for w in _TOK.findall(unicodedata.normalize("NFKC", text).lower()):
        toks.append(w)
        if not _HAN.match(w):
            continue
        for suf in _SUF:
            if w.endswith(suf) and len(w) - len(suf) >= 2:
                toks.append(w[: -len(suf)]); break
        if len(w) >= 3:
            toks.extend(w[i:i + 2] for i in range(len(w) - 1))
    return toks
cv = CountVectorizer(analyzer=ktok, dtype=np.float32); tf = cv.fit_transform(DOCS).tocsr()
k1, b = 1.5, 0.75
dl = np.asarray(tf.sum(1)).ravel(); avg = dl.mean(); df = np.bincount(tf.indices, minlength=tf.shape[1])
idf = np.log(1.0 + (ND - df + 0.5) / (df + 0.5)).astype(np.float32)
rows_ = np.repeat(np.arange(ND), np.diff(tf.indptr)); v = tf.data
tf.data = (v * (k1 + 1) / (v + k1 * (1 - b + b * dl[rows_] / avg)) * idf[tf.indices]).astype(np.float32)
Wm = tf.T.tocsr()
def rank(text):
    terms = [cv.vocabulary_[t] for t in dict.fromkeys(ktok(text)) if t in cv.vocabulary_]
    if not terms:
        return list(range(DEPTH))
    sc = np.asarray(Wm[terms].sum(0)).ravel()
    top = np.argpartition(-sc, DEPTH)[:DEPTH]
    return [int(i) for i in top[np.lexsort((top, -sc[top]))]]
D = json.load(open(sys.argv[1], encoding="utf-8"))
res = {}
for kind in ("exp", "lay"):
    res[kind] = {}
    for d in D:
        r = rank(d[kind]); g = set(d["gold"])
        res[kind][d["wid"]] = {"r10": len(g & set(r[:10])) / len(g), "r3": len(g & set(r[:3])) / len(g), "r100": len(g & set(r)) / len(g), "top": r}
    for m in ("r3", "r10", "r100"):
        print(kind, m, round(sum(x[m] for x in res[kind].values()) / len(D), 3))
rng = random.Random(0); diffs = [res["exp"][d["wid"]]["r10"] - res["lay"][d["wid"]]["r10"] for d in D]
bs = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(5000))
print(f"전문가 − 일반인 (상위 10 정답 비율) {sum(diffs) / len(diffs):+.3f} [{bs[125]:+.3f}, {bs[4874]:+.3f}]  n={len(D)}")
for key in ("style", "hops"):
    if key in D[0]:
        for val in sorted(set(d[key] for d in D), key=str):
            sub = [d["wid"] for d in D if d[key] == val]
            print(f"  {key}={val} n={len(sub)} 전문가 {sum(res['exp'][w]['r10'] for w in sub) / len(sub):.3f} 일반인 {sum(res['lay'][w]['r10'] for w in sub) / len(sub):.3f}")
json.dump(res, open(sys.argv[1].replace(".json", "_bm25.json"), "w"), ensure_ascii=False)
