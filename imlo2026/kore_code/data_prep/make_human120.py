import json, random, csv, re, collections, sys
sys.stdout.reconfigure(encoding="utf-8")
S = "_session/secret/"
R = {o["kid"]: o for o in json.load(open(S+"koblex_rebuilt.json", encoding="utf-8"))}
SP = json.load(open(S+"koblex_split.json", encoding="utf-8"))
OLD = json.load(open(S+"koblex_human60.json", encoding="utf-8"))
KQ = [json.loads(l) for l in open("_session/ext/KoBLEX/experiments/source/koblex.jsonl", encoding="utf-8") if l.strip()]
assert len(OLD) == 60 and len({o["kid"] for o in OLD}) == 60
own = {w: [o for o in OLD if o["writer"] == w] for w in ("writerA","writerB","writerC")}
assert all(len(v) == 20 for v in own.values())
sj = sorted(own["writerA"], key=lambda o: o["kid"])           # 문항 번호(K번호) 순
give = {"writerB": sj[0::2], "writerC": sj[1::2]}
used = {o["kid"] for o in OLD}
pool = sorted(k for k, v in SP.items() if v == "test" and k not in used)
rng = random.Random(20261122); new = rng.sample(pool, 60)
newp = {"writerB": new[:30], "writerC": new[30:]}
def rec(kid): r = R[kid]; return {"kid": kid, "koblex_id": r["koblex_id"], "n_hops": r["n_hops"]}
rows = {}
for w in ("writerB","writerC"):
    L = [dict(rec(o["kid"]), src="기존") for o in own[w]] + [dict(rec(o["kid"]), src="writerA이관") for o in give[w]] + [dict(rec(k), src="신규") for k in newp[w]]
    L.sort(key=lambda d: d["kid"]); assert len(L) == 60; rows[w] = L
allk = [d["kid"] for w in rows for d in rows[w]]; assert len(set(allk)) == 120
KEY = []; n = 0
RULES = ["상황 설명만 보고 쓴다", "법률 용어·법 이름·조 번호 금지", "AI에게 문장을 쓰게 하거나 고치게 하지 않는다", "서로 질문을 보지 않는다", "마감 11/24(화) 밤 10시"]
leak = []
for w in ("writerB","writerC"):
    with open(f"human/{w}_60.csv", "w", encoding="utf-8-sig", newline="") as f:
        c = csv.writer(f)
        for i, t in enumerate(RULES, 1): c.writerow([f"규칙 {i}) {t}"])
        c.writerow([]); c.writerow(["번호", "상황 설명", "질문"])
        for d in rows[w]:
            n += 1; hid = "H%03d" % n
            r = R[d["kid"]]; assert KQ[int(r["koblex_row"])]["id"] == r["koblex_id"]
            bg = re.sub(r"\s+", " ", KQ[int(r["koblex_row"])]["background"]).strip()
            if re.search(r"\d+\s?조|「|법률|제\d", bg): leak.append((hid, bg[:60]))
            c.writerow([hid, bg, ""])
            KEY.append({"hid": hid, "kid": d["kid"], "koblex_id": d["koblex_id"], "n_hops": d["n_hops"], "writer": w})
json.dump(KEY, open("human/key_비공개.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("풀", len(pool), "뽑음", len(new))
for w in rows:
    c = collections.Counter(SP[d["kid"]] for d in rows[w]); s = collections.Counter(d["src"] for d in rows[w])
    print(w, len(rows[w]), "시험", c["test"], "연습", c["dev"], dict(s))
t = collections.Counter(SP[k] for k in allk); print("합계 시험", t["test"], "연습", t["dev"])
print("기존 60 중 시험", sum(SP[o["kid"]]=="test" for o in OLD))
print("배경 글에 조 번호/법 표기 의심:", len(leak), leak[:5])
