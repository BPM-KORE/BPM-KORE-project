"""5차(마지막 AI 몫, 사후 참고). GPU 없음, 원본은 읽기만.
1) 상위 3·5에 정답이 하나도 없는 비율(사용자가 실제로 보는 칸).
2) "확신 낮음" 경고: 연습 반(AI판)에서 1등 재순위 점수 문턱을 정하고, 시험 반·사람 질문 시험 반에서 커버리지와 정확도를 본다.
3) 보고서용 그림 2개(그림 데이터는 기록 숫자 그대로)."""
import json, csv, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
B = os.environ.get("KORE_DIR", "KORE_brev"); OUT = os.environ.get("OUT", "out5"); os.makedirs(OUT, exist_ok=True)
K3 = json.load(open(f"{B}/results/20261121_1300/result_k3.json", encoding="utf-8"))
K7 = json.load(open(f"{B}/results/latest_v7_backup_2026-11-27/result_k7.json", encoding="utf-8"))
KH = json.load(open(f"{B}/results/latest/result_k7h.json", encoding="utf-8"))
G = {o["kid"]: set(o["gold_uid"]) for o in json.load(open(f"{B}/_session/secret/koblex_rebuilt.json", encoding="utf-8"))}
SPLIT = json.load(open(f"{B}/_session/secret/koblex_split.json", encoding="utf-8"))
H2K = {h["hid"]: h["kid"] for h in json.load(open(f"{B}/human/key_비공개.json", encoding="utf-8"))}
S, A, T = K3["src"]["klay"], K3["rr8"]["klay"], K7["rr8T"]["klay"]
HS, HA, HT = KH["src"]["khum"], KH["rr8"]["khum"], KH["rr8T"]["khum"]
def ranked(src, sc, q, d):
    c = list(src[q]["q"][:d]); pos = {x: n for n, x in enumerate(c)}; return sorted(c, key=lambda x: (-sc[q][str(x)], pos[x]))
DEV = sorted(q for q in S if SPLIT[q] == "dev"); TEST = sorted(q for q in S if SPLIT[q] == "test")
HT84 = sorted(h for h in HS if SPLIT[H2K[h]] == "test")
rep = []
def P(s): print(s); rep.append(s)

# 1. 상위 k에 정답 없음
P("== 1. 상위 k개에 정답이 하나도 없는 질문 비율")
for lab, qs, src, sc, d, gold in (("AI판 시험 113 상대(기본 100)", TEST, S, A, 100, lambda q: G[q]), ("AI판 시험 113 v7(가르친 50)", TEST, S, T, 50, lambda q: G[q]),
                                   ("사람 시험 84 상대", HT84, HS, HA, 100, lambda h: G[H2K[h]]), ("사람 시험 84 v7", HT84, HS, HT, 50, lambda h: G[H2K[h]])):
    out = []
    for k in (1, 3, 5, 10):
        out.append(f"상위{k} {np.mean([not (gold(q) & set(ranked(src, sc, q, d)[:k])) for q in qs]):.3f}")
    P(f"   {lab}: " + ", ".join(out))

# 2. 확신 낮음 경고
top1 = lambda src, sc, q, d: sc[q][str(ranked(src, sc, q, d)[0])]
r10 = lambda src, sc, q, d, g: len(g & set(ranked(src, sc, q, d)[:10])) / len(g)
dev_s = np.array([top1(S, T, q, 50) for q in DEV])
P("\n== 2. '확신 낮음' 경고 (v7, 1등 조문의 재순위 점수가 문턱보다 낮으면 경고). 문턱은 연습 반 AI판 점수의 분위수로 정함")
P("   경고 비율(연습 반 기준) | 시험 AI판: 경고 안 한 질문 비율 / 그 질문 상위10 / 경고한 질문 상위10 | 사람 시험 84: 같은 순서")
rows = []
for qf in (0.0, 0.1, 0.2, 0.3):
    th = np.quantile(dev_s, qf) if qf > 0 else -1e9
    def split(qs, src, sc, gold):
        a = [q for q in qs if top1(src, sc, q, 50) >= th]; b = [q for q in qs if top1(src, sc, q, 50) < th]
        f = lambda xs: np.mean([r10(src, sc, q, 50, gold(q)) for q in xs]) if xs else float("nan")
        return len(a) / len(qs), f(a), f(b)
    t = split(TEST, S, T, lambda q: G[q]); h = split(HT84, HS, HT, lambda x: G[H2K[x]])
    rows.append((qf, th, t, h))
    P(f"   {int(qf*100):>3d}% (문턱 {th:.3f}) | {t[0]:.2f} / {t[1]:.3f} / {t[2]:.3f} | {h[0]:.2f} / {h[1]:.3f} / {h[2]:.3f}")
P("   읽는 법: 사람 질문은 점수가 낮게 나와 같은 문턱에서 경고가 더 많이 뜬다. 문턱은 연습 반에서만 정했지만, 이 분석 자체는 결과를 본 뒤의 사후 설계 참고다.")

# 3. 그림
fp = [f for f in font_manager.findSystemFonts() if "NotoSansCJK" in f and ("Regular" in f or "-R" in f)]
if fp: font_manager.fontManager.addfont(fp[0]); plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp[0]).get_name()
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
C_OK, C_RANK, C_FIND = "#2a6f97", "#f4a261", "#9aa0a6"
# 그림 1: 정답 조문 221개가 어디 있었나 (시험 반, 깊이 50)
fig, ax = plt.subplots(figsize=(7, 2.8))
data = [("가르치기 전\n(기본 재순위)", 149, 25, 47), ("가르친 뒤\n(v7)", 166, 8, 47)]
for i, (lab, ok, rk, fd) in enumerate(data):
    ax.barh(i, ok, color=C_OK); ax.barh(i, rk, left=ok, color=C_RANK); ax.barh(i, fd, left=ok + rk, color=C_FIND)
    for x0, w, t in ((0, ok, f"상위 10 안 {ok}"), (ok, rk, f"{rk}"), (ok + rk, fd, f"후보 밖 {fd}")):
        ax.text(x0 + w / 2, i, t, ha="center", va="center", color="white" if w > 20 else "black", fontsize=10)
ax.set_yticks([0, 1], [d[0] for d in data]); ax.invert_yaxis(); ax.set_xlim(0, 221); ax.set_xlabel("시험 반 정답 조문 221개")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_OK, C_RANK, C_FIND)], labels=["찾고 알아봄", "후보에 있지만 11위 밖(알아보기 실패)", "후보 50개 밖(찾기 실패)"],
          loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False, fontsize=9)
ax.set_title("가르친 재순위는 알아보기 실패를 25→8개로 줄였고, 남은 실패는 찾기 단계에 있다", fontsize=11, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/그림1_실패위치.png", dpi=200); plt.close(fig)
# 그림 2: 같은 문항, 사람 질문 길이별 v7 점수
fig, ax = plt.subplots(figsize=(6.5, 3.2))
grp = ["짧음\n(평균 39자, 28개)", "중간\n(67자, 29개)", "긺\n(109자, 27개)"]; ai = [0.851, 0.822, 0.741]; hu = [0.357, 0.632, 0.562]
x = np.arange(3); w = 0.36
b1 = ax.bar(x - w / 2, ai, w, color="#9aa0a6", label="AI가 쓴 일반인 질문"); b2 = ax.bar(x + w / 2, hu, w, color="#2a6f97", label="사람이 쓴 질문")
for b in list(b1) + list(b2): ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", fontsize=9)
ax.set_xticks(x, grp); ax.set_ylim(0, 1); ax.set_ylabel("v7 상위 10 정답 비율"); ax.legend(frameon=False, fontsize=9, loc="upper right")
ax.set_title("같은 문항인데 짧은 사람 질문에서 특히 정답을 놓친다 (시험 반 84, 사후 탐색)", fontsize=11, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/그림2_질문길이.png", dpi=200); plt.close(fig)
P("\n== 3. 그림: 그림1_실패위치.png, 그림2_질문길이.png (숫자는 extra_k7.txt 3절과 4차 분석 출력 그대로)")
open(f"{OUT}/5차분석_출력.txt", "w", encoding="utf-8").write("\n".join(rep) + "\n")
