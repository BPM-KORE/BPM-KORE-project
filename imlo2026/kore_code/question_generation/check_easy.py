import sys, re, csv
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, "_session")
from easy120 import E
print("개수", len(E))
bg = {}
for w in ("writerB", "writerC"):
    for r in csv.reader(open(f"human/{w}_60.csv", encoding="utf-8-sig")):
        if r and re.fullmatch(r"H\d{3}", r[0]): bg[r[0]] = r[1]
print("빠진", [k for k in bg if k not in E], "남는", [k for k in E if k not in bg])
for k, v in E.items():
    if re.search(r"(?<![가-힣])[갑을병정](?=[은는이가의에]|\s)", v): print("갑을병 의심", k)
    if re.search(r"\d+조", v): print("조번호 의심", k)
    ln = re.findall(r"[가-힣]+법(?![가-힣])", v)
    if ln: print("법 이름 의심", k, ln)
    a = {x.replace(",", "") for x in re.findall(r"\d[\d,]*", bg[k])}; b = {x.replace(",", "") for x in re.findall(r"\d[\d,]*", v)}
    if a - b: print("숫자 누락", k, a - b)
    s = len(re.findall(r"[.]\s|[.]$", v))
    if s > 3 or s < 2: print("문장수", k, s)
