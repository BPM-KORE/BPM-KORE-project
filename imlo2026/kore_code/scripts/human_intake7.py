"""사람이 쓴 질문(H01~H60) 접수 → khum.json (v7용). 사용: python3 human_intake7.py <writer1.txt> <writer2.txt> <writer3.txt> [--out out/khum.json]
파일 형식: 줄마다 'H01: 쓴 글'. 글이 여러 줄이면 다음 'H번호:'가 나올 때까지 이어 붙인다. 정답은 khum.json에 넣지 않는다."""
import os
import sys, re, json, argparse
ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--out", default=os.path.join(os.environ.get("KORE_WORK","work"),"out","khum.json")); a = ap.parse_args()
H = {h["hid"]: h for h in json.load(open(os.path.join(os.environ.get("KORE_WORK","work"),"secret","koblex_human60.json"), encoding="utf-8"))}
got, src, notes = {}, {}, []
for fn in a.files:
    cur = None
    for line in open(fn, encoding="utf-8-sig", errors="replace").read().splitlines():
        m = re.match(r"\s*[Hh]\s*0*(\d{1,2})\s*[:：.)\]]\s*(.*)", line)
        if m:
            cur = "H%02d" % int(m.group(1))
            if cur in got: notes.append(f"{cur}: 두 번 나옴({src[cur]}, {fn}) → 나중 것을 씀")
            got[cur] = m.group(2).strip(); src[cur] = fn
        elif cur and line.strip() and not re.search(r"걸린\s*시간|분\s*걸", line):
            got[cur] += " " + line.strip()
keep = {}
for hid in sorted(H):
    t = re.sub(r"\s+", " ", got.get(hid, "")).strip()
    if not t: notes.append(f"{hid}({H[hid]['writer']}): 없음"); continue
    if re.fullmatch(r"(모르겠음|건너뜀|패스|x|X|-)\.?", t) or len(t) < 8: notes.append(f"{hid}: 건너뜀 표시 또는 너무 짧음 → 뺌"); continue
    if re.search(r"제?\s?\d+\s?조|갑|을(?=[이가은는과와 ])", t): notes.append(f"{hid}: 조 번호나 갑·을이 보임(빼지는 않음): {t[:40]}")
    keep[hid] = t
for h in got:
    if h not in H: notes.append(f"{h}: 배정에 없는 번호 → 뺌")
json.dump(keep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print(f"받은 질문 {len(keep)}/60 → {a.out}"); [print(" ", n) for n in notes]
