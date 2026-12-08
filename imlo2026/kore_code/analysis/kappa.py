"""실패유형_2인분류.csv에서 두 사람이 붙인 유형이 얼마나 같은지(코헨 카파) 계산한다.
사용: python kappa.py 실패유형_2인분류.csv
두 칸(유형_첫째사람, 유형_둘째사람)이 모두 채워진 행만 쓴다. 유형 이름은 글자가 같아야 같은 것으로 센다(띄어쓰기는 무시)."""
import csv, sys, collections
rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "실패유형_2인분류.csv", encoding="utf-8-sig")))
norm = lambda s: "".join(s.split())
pairs = [(norm(r["유형_첫째사람"]), norm(r["유형_둘째사람"])) for r in rows if r["유형_첫째사람"].strip() and r["유형_둘째사람"].strip()]
n = len(pairs)
if n == 0: sys.exit("두 사람이 모두 채운 행이 없다")
po = sum(a == b for a, b in pairs) / n
ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
print(f"행 {n}개, 그대로 일치 {po:.3f}, 우연히 맞을 비율 {pe:.3f}, 코헨 카파 {kappa:.3f}")
print("읽는 법(흔히 쓰는 기준): 0.4 미만 약함, 0.4~0.6 보통, 0.6~0.8 상당, 0.8 이상 거의 완전")
print("유형별 개수(첫째/둘째):")
for k in sorted(set(ca) | set(cb), key=lambda k: -(ca[k] + cb[k])): print(f"  {k}: {ca[k]} / {cb[k]}")
