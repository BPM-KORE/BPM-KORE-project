"""사람이 쓴 질문(H001~H120) 접수 → khum.json (v7용). 사용: python3 human_intake120.py <writerB.txt> <writerC.txt> [--out out/khum.json] [--key human/key_비공개.json]
파일 형식: 줄마다 'H001: 쓴 글'. 글이 여러 줄이면 다음 'H번호:'가 나올 때까지 이어 붙인다. 정답은 khum.json에 넣지 않는다.
같은 번호가 두 번 나오면 덮어쓰지 않고 오류로 멈춘다(khum.json을 쓰지 않음)."""
import os
import sys, re, json, argparse
ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--out", default=os.path.join(os.environ.get("KORE_WORK", "work"), "out", "khum.json")); ap.add_argument("--key", default="/home/claude/work/secret/key_비공개.json"); a = ap.parse_args()
H = {h["hid"]: h for h in json.load(open(a.key, encoding="utf-8"))}
got, src, notes, dups = {}, {}, [], []
for fn in a.files:
    cur = None
    for line in open(fn, encoding="utf-8-sig", errors="replace").read().splitlines():
        m = re.match(r"\s*[Hh]\s*0*(\d{1,3})\s*[:：.)\]]\s*(.*)", line)
        if m:
            cur = "H%03d" % int(m.group(1))
            if cur in got: dups.append(f"{cur}: 두 번 나옴({src[cur]}, {fn})")
            got[cur] = m.group(2).strip(); src[cur] = fn
        elif cur and line.strip() and not re.search(r"걸린\s*시간|분\s*걸", line):
            got[cur] += " " + line.strip()
if dups:
    print("번호가 겹쳐 멈춤(khum.json을 쓰지 않음):"); [print(" ", d) for d in dups]; sys.exit(1)
keep, unknown, dropped = {}, [], []
for hid in sorted(H):
    t = re.sub(r"\s+", " ", got.get(hid, "")).strip()
    if not t: notes.append(f"{hid}({H[hid]['writer']}): 없음"); continue
    if re.fullmatch(r"[\"'“”]?모름[\"'“”]?[.!~ ]*", t): unknown.append(hid); notes.append(f"{hid}({H[hid]['writer']}): 모름 → 뺌"); continue
    if re.fullmatch(r"(모르겠음|건너뜀|패스|x|X|-)\.?", t) or len(t) < 8: notes.append(f"{hid}: 건너뜀 표시 또는 너무 짧음 → 뺌"); continue
    if re.search(r"제?\s?\d+\s?조|갑|을(?=[이가은는과와 ])", t): notes.append(f"{hid}: 조 번호나 갑·을이 보임(빼지는 않음): {t[:40]}")
    # 추가3 2절 + 추가4 6절 필터(공백 포함 15자 미만, "○○법" 낱말, "제○조")
    laws = [w for w in re.findall(r"[가-힣]*법(?=(?:에서|에게|으로|부터|까지|이나|이랑|이라|에|은|는|이|가|을|를|의|상|로|과|와|도|만){0,3}(?![가-힣]))", t)
            if len(w) > 1 and not re.search(r"(불법|합법|위법|적법|방법|사법)$", w) and w != "근거법"]
    why = "15자 미만" if len(t) < 15 else "법 이름" if laws else "제○조" if re.search(r"제\s?\d+\s?조", t) else None
    if why: dropped.append((hid, why)); notes.append(f"{hid}({H[hid]['writer']}): {why} → 뺌 {laws}"); continue
    keep[hid] = t
for h in got:
    if h not in H: notes.append(f"{h}: 배정에 없는 번호 → 뺌")
json.dump(keep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print(f"받은 질문 {len(keep)}/{len(H)} → {a.out}"); print(f"'모름'이라고 써서 뺀 문항: {len(unknown)}개 {unknown}"); print(f"필터로 뺀 문항: {len(dropped)}개 {dropped}"); [print(" ", n) for n in notes]
