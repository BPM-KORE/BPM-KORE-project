import os
import json, random, re

R = json.load(open(sys.argv[1]))
REB = json.load(open(os.path.join(os.environ.get('KORE_WORK','work'),'secret','koblex_rebuilt.json')))
SPLIT = json.load(open(os.path.join(os.environ.get('KORE_WORK','work'),'secret','koblex_split.json')))

SRC = R["src"]["klay"]; RR = R["rr8"]["klay"]; RRB = R["rr8B"]["klay"]
TAKE = R["meta"]["take"]
GOLD = {str(d["kid"]): set(int(x) for x in d["gold_uid"]) for d in REB}
KIDS = [k for k in SPLIT if k in SRC and k in GOLD]
DEV = [k for k in KIDS if SPLIT[k] == "dev"]
TEST = [k for k in KIDS if SPLIT[k] == "test"]
print("take:", TAKE)
print("n split=%d  in src=%d  dev=%d test=%d  gold-missing=%d" % (
    len(SPLIT), len(KIDS), len(DEV), len(TEST), sum(1 for k in SPLIT if k not in GOLD)))

NOTES = {"missing_rr8": 0, "nonnumeric_sub": 0}

def subkey(s):
    m = re.match(r"sub(\d+)$", s)
    if not m:
        NOTES["nonnumeric_sub"] += 1
        return (1, 0, s)
    return (0, int(m.group(1)), s)

def cands(kid, depth, paths):
    s = SRC[kid]
    out = [int(x) for x in s["q"][:depth]]
    seen = set(out)
    for p in paths:
        if p == "sub":
            lists = [s[k] for k in sorted((k for k in s if k.startswith("sub")), key=subkey)]
        else:
            lists = [s.get(p, [])]
        cap = TAKE.get(p)
        for L in lists:
            L = L if cap is None else L[:cap]
            for x in L:
                x = int(x)
                if x not in seen:
                    seen.add(x); out.append(x)
    return out

CACHE = {}
def qm(kid, depth, paths, useB=False):
    key = (kid, depth, tuple(paths), useB)
    if key in CACHE: return CACHE[key]
    c = cands(kid, depth, paths)
    rr = RR[kid]; rb = RRB.get(kid, {})
    def sc(d):
        v = rr.get(str(d))
        if v is None:
            NOTES["missing_rr8"] += 1
            v = float("-inf")
        if useB:
            b = rb.get(str(d))
            v = v + (v if b is None else b)
        return v
    order = sorted(range(len(c)), key=lambda i: (-sc(c[i]), i))
    ranked = [c[i] for i in order]
    g = GOLD[kid]; top = ranked[:10]
    r10 = len(g & set(top)) / len(g)
    all10 = 1.0 if g <= set(top) else 0.0
    mrr = 0.0
    for i, d in enumerate(top):
        if d in g:
            mrr = 1.0 / (i + 1); break
    pool = len(g & set(c)) / len(g)
    CACHE[key] = (r10, all10, mrr, pool)
    return CACHE[key]

def agg(ks, depth, paths, useB=False):
    ms = [qm(k, depth, paths, useB) for k in ks]
    n = len(ms)
    return tuple(sum(m[i] for m in ms) / n for i in range(4))

print("\n== DEV, depth only ==")
best = None
for d in (20, 50, 100):
    a = agg(DEV, d, [])
    print("depth %3d  r10=%.3f all10=%.3f mrr=%.3f pool=%.3f   (r10 raw %.6f)" % (d, a[0], a[1], a[2], a[3], a[0]))
    if best is None or a[0] > best[1] + 1e-12:
        best = (d, a[0])
DEPTH = best[0]
print("chosen depth:", DEPTH)

TH = {"nbr": .015, "follow": .015, "q4": .015, "idx": .015, "sub": .03, "rw": .03, "hop2": .03}
SETS = {"v5": ["nbr", "follow", "q4", "sub", "rw", "hop2"],
        "v6": ["idx", "nbr", "follow", "q4", "sub", "rw", "hop2"],
        "v6fast": ["idx", "nbr", "follow", "q4"]}
EPS = 1e-9
FINAL = {}
for name, allowed in SETS.items():
    print("\n== selection %s  allowed=%s ==" % (name, allowed))
    cur = []
    rnd = 0
    while True:
        rnd += 1
        base = agg(DEV, DEPTH, cur)
        rest = [p for p in allowed if p not in cur]
        if not rest: break
        print(" round %d  current=%s  dev r10=%.3f mrr=%.3f" % (rnd, cur, base[0], base[2]))
        passed = []
        for p in rest:
            a = agg(DEV, DEPTH, cur + [p])
            g = a[0] - base[0]; dm = a[2] - base[2]
            ok = (g >= TH[p] - EPS) and (dm >= -0.01 - EPS)
            print("   + %-6s gain=%+.3f  mrr_change=%+.3f  pool=%.3f  thr=%.3f  %s" % (p, g, dm, a[3], TH[p], "PASS" if ok else "-"))
            if ok: passed.append((g, p))
        if not passed:
            print("   -> none pass, stop"); break
        mg = max(g for g, _ in passed)
        pick = [p for g, p in passed if abs(g - mg) < 1e-12][0]
        cur = cur + [pick]
        print("   -> add", pick)
    FINAL[name] = (DEPTH, cur)
    a = agg(DEV, DEPTH, cur); b = agg(DEV, DEPTH, cur, True)
    print(" chosen %s: depth=%d paths=%s  dev r10=%.3f all10=%.3f mrr=%.3f pool=%.3f" % (name, DEPTH, cur, a[0], a[1], a[2], a[3]))
    print(" rr8+rr8B dev r10=%.3f  gain=%+.3f (thr 0.015)  mrr_change=%+.3f" % (b[0], b[0] - a[0], b[2] - a[2]))

print("\n== TEST ==")
OPP = {"opp20": (20, []), "opp100": (100, [])}
res = {}
for n, (d, p) in list(OPP.items()) + list(FINAL.items()):
    a = agg(TEST, d, p); res[n] = a
    print("%-7s depth=%3d paths=%-28s r10=%.3f all10=%.3f mrr=%.3f pool=%.3f" % (n, d, p, a[0], a[1], a[2], a[3]))
strong = "opp100" if res["opp100"][0] > res["opp20"][0] else "opp20"
print("strongest opponent:", strong, "(r10 raw %.6f vs %.6f)" % (res["opp20"][0], res["opp100"][0]))
sd, sp = OPP[strong]
for n, (d, p) in FINAL.items():
    diffs = [qm(k, d, p)[0] - qm(k, sd, sp)[0] for k in TEST]
    N = len(diffs); mean = sum(diffs) / N
    rng = random.Random(0)
    bs = []
    for _ in range(5000):
        bs.append(sum(diffs[rng.randrange(N)] for _ in range(N)) / N)
    bs.sort()
    lo = bs[int(0.025 * 5000)]; hi = bs[int(0.975 * 5000) - 1]
    up = sum(1 for x in diffs if x > 1e-12); dn = sum(1 for x in diffs if x < -1e-12)
    print("%-7s vs %s: mean diff r10=%+.3f  95%% CI [%+.3f, %+.3f]  higher=%d lower=%d same=%d  (n=%d)" % (n, strong, mean, lo, hi, up, dn, N - up - dn, N))

print("\n== ALL %d questions ==" % len(KIDS))
print("(20,[])  r10=%.6f" % agg(KIDS, 20, [])[0])
print("(100,[]) r10=%.6f" % agg(KIDS, 100, [])[0])
print("\nnotes:", NOTES, " q lens:", sorted(set(len(SRC[k]["q"]) for k in KIDS)),
      " path keys:", sorted(set(re.sub(r"\d+$", "#", x) if x.startswith("sub") else x for k in KIDS for x in SRC[k])))
