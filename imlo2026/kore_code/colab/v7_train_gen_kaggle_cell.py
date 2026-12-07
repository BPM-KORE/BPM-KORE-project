# KORE v7 — 재순위 모델을 가르칠 교재 만들기 (Kaggle 무료 GPU용, 셀 하나)
# 조문을 보고 "일반인이 상담 게시판에 올릴 법한 글"을 만든다. 조문 하나짜리 8,000개 + 조문 둘짜리 3,000개 = 11,000개.
# 쓰는 법: 오른쪽 설정에서 Accelerator = GPU T4 x2, Internet = On 으로 두고 오른쪽 위 Save Version → Save & Run All (Commit).
#          창을 닫아도 돈다. 끝나면 그 버전의 Output 에 v7_train.zip 이 생긴다. 그것을 내려받아 Documents/KORE_brev/kaggle/ 에 넣는다.
# 이어 하기: 다 못 만들었으면 Add Input 으로 지난 버전의 Output 을 붙이고 다시 Save & Run All. 만든 것은 건너뛴다.
# 시험 질문은 여기 없다. 조문만 보고 만든다. 규칙은 KORE_v7_사전지정_2026-11-21.md 3절.
import os, sys, json, time, glob, shutil, subprocess, zipfile

MAX_HOURS = 10.5         # Kaggle 한 번 실행 한도가 12시간이라 그 전에 스스로 멈춘다(보통 3~4시간이면 끝난다)

FAKE = os.environ.get("KORE_FAKE") == "1"
WORK = os.environ.get("KORE_WORK") or "/kaggle/working"
INPUT = os.environ.get("KORE_INPUT") or "/kaggle/input"
KOBLEX = os.environ.get("KORE_KOBLEX_DIR") or "/tmp/KoBLEX"
OUT = f"{WORK}/v7_train"; T0 = time.time(); SHARD = 1000
MAX_SEC = float(os.environ.get("KORE_MAX_SEC", MAX_HOURS * 3600))
GEN_MODEL, GEN_REV = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)

# 조문 읽기와 "무엇을 만들지" 목록. 지켜보는 쪽과 일꾼이 똑같은 목록을 쓰도록 한 군데에 둔다.
COMMON = r'''
import os, json, re, random, collections
KOBLEX = os.environ["KORE_KOBLEX_DIR"]
SIX = ("대한민국헌법", "민법", "형법", "상법", "민사소송법", "형사소송법")
_seen, DOCS, HIER = {}, [], []
for _l in open(f"{KOBLEX}/experiments/source/statute.jsonl", encoding="utf-8"):
    if _l.strip():
        _r = json.loads(_l); _t = _r["hierarchy"] + _r["content"]
        if _t not in _seen:
            _seen[_t] = len(DOCS); DOCS.append(_t); HIER.append(_r["hierarchy"])
_ART = re.compile(r"^(.*?)\s(\d+)조(?:\s+(\d+))?\s"); ART_DOCS = collections.defaultdict(list)
for _i, _h in enumerate(HIER):
    _m = _ART.match(_h + " ")
    if _m:
        ART_DOCS[(_m.group(1), int(_m.group(2)), int(_m.group(3) or 0))].append(_i)
akey = lambda k: f"{k[0]}|{k[1]}|{k[2]}"
text = lambda k, n: "\n".join(DOCS[i] for i in ART_DOCS[k])[:n]
_arts = sorted(ART_DOCS); _six = [k for k in _arts if k[0] in SIX]; _rest = [k for k in _arts if k[0] not in SIX]
_rng = random.Random(20261122)
_singles = _rng.sample(_six, min(3000, len(_six))) + _rng.sample(_rest, min(5000, len(_rest)))
_nxt = {_arts[i]: _arts[i + 1] for i in range(len(_arts) - 1) if _arts[i][0] == _arts[i + 1][0]}     # 같은 법에서 바로 다음 조
_p6 = [k for k in _six if k in _nxt]; _pr = [k for k in _rest if k in _nxt]
_pairs = [(k, _nxt[k]) for k in _rng.sample(_p6, min(1200, len(_p6))) + _rng.sample(_pr, min(1800, len(_pr)))]
ITEMS = [("s:" + akey(k), (k,)) for k in _singles] + [("p:" + akey(a) + "+" + akey(b), (a, b)) for a, b in _pairs]
_rng.shuffle(ITEMS)
P1 = ("다음은 대한민국 법령의 한 조문이다.\n"
      "법을 전혀 모르는 일반인이, 이 조문이 답이 되는 일을 실제로 겪고 인터넷 상담 게시판에 올린 글을 하나 써라.\n"
      "자기 처지(하는 일, 사는 곳, 상대가 누구인지, 금액이나 기간 같은 사정)를 두세 문장으로 편하게 말하고 마지막에 궁금한 것을 물어라.\n"
      "법률 용어, 법 이름, 조 번호는 쓰지 말고 평소 쓰는 말로 써라. 조문의 낱말을 그대로 옮기지 마라. 글만 출력하라.\n\n조문:\n{a}")
P2 = ("다음은 대한민국 법령의 조문 두 개다.\n"
      "법을 전혀 모르는 일반인이, 두 조문이 모두 답에 필요한 일을 실제로 겪고 인터넷 상담 게시판에 올린 글을 하나 써라.\n"
      "자기 처지를 두세 문장으로 편하게 말하고, 두 조문에 하나씩 걸리는 궁금한 점 두 가지를 물어라.\n"
      "법률 용어, 법 이름, 조 번호는 쓰지 말고 평소 쓰는 말로 써라. 조문의 낱말을 그대로 옮기지 마라. 글만 출력하라.\n\n조문 1:\n{a}\n\n조문 2:\n{b}")
def prompt(keys):
    return P1.format(a=text(keys[0], 1000)) if len(keys) == 1 else P2.format(a=text(keys[0], 700), b=text(keys[1], 700))
'''

WORKER = COMMON + r'''
import sys, time, gc
FAKE = os.environ.get("KORE_FAKE") == "1"
OUT, WID = os.environ["KORE_OUT"], os.environ["KORE_WID"]
DEADLINE = float(os.environ["KORE_DEADLINE"]); MY = [int(x) for x in os.environ["KORE_SHARDS"].split(",") if x]
SHARD = 1000; T0 = time.time()
GEN_MODEL, GEN_REV = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
def log(m): print(f"[일꾼 {WID} {time.time() - T0:6.0f}s] {m}", flush=True)
if not FAKE:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEN_MODEL, revision=GEN_REV, padding_side="left")
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    try: model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, revision=GEN_REV, dtype=torch.float16)
    except TypeError: model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, revision=GEN_REV, torch_dtype=torch.float16)
    model = model.to("cuda").eval(); log("모델 올림")
CAP = [32]
def generate(prompts):
    if FAKE:
        time.sleep(0.01)
        return ["저는 가게를 하는데요. " + p[-25:].replace("\n", " ") + " 이럴 땐 어떻게 해야 하나요?" for p in prompts]
    outs, st = [], 0
    while st < len(prompts):
        n = len(prompts[st]); bs = min(CAP[0], 32 if n <= 700 else 24 if n <= 1100 else 16)     # 긴 것은 적게 묶는다(T4 메모리)
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts[st:st + bs]]
        try:
            enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                o = model.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=tok.pad_token_id)
        except Exception as exc:
            if not any(w in str(exc).lower() for w in ("out of memory", "alloc")) or bs == 1: raise
            gc.collect(); torch.cuda.empty_cache(); CAP[0] = max(1, bs // 2); log(f"메모리 부족, 묶음을 줄인다: {CAP[0]}"); continue
        outs += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in o]
        st += len(chats)
    return outs
made = 0
for s in MY:
    part = ITEMS[s * SHARD:(s + 1) * SHARD]; path = f"{OUT}/part_{s:04d}.json"
    G = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    left = sorted([(i, prompt(k)) for i, k in part if i not in G], key=lambda x: -len(x[1]))     # 길이가 비슷한 것끼리 묶어 빠르게
    for st in range(0, len(left), 96):
        ks = left[st:st + 96]
        for (i, _), t in zip(ks, generate([p for _, p in ks])): G[i] = t
        tmp = path + ".tmp"; json.dump(G, open(tmp, "w", encoding="utf-8"), ensure_ascii=False); os.replace(tmp, path)
        made += len(ks)
        log(f"파일 {s:04d}: {len(G)}/{len(part)} | 이번 실행 {made}개, {made / max(1, time.time() - T0) * 3600:.0f}개/시간")
        if time.time() > DEADLINE: break
    if time.time() > DEADLINE: log("시간이 다 돼서 멈춘다"); break
log("끝")
'''

# 1) 준비: GPU 수, 꾸러미, 조문 원본, 모델 내려받기
if FAKE:
    NW = int(os.environ.get("KORE_FAKE_NW", 2))
else:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    gpus = [x for x in r.stdout.strip().split("\n") if x.strip()] if r.returncode == 0 else []
    assert gpus, "GPU가 없다. 오른쪽 설정 Accelerator 를 GPU T4 x2 로 바꾼다(전화번호 인증이 돼 있어야 고를 수 있다)."
    NW = len(gpus); log(f"GPU {NW}개: {gpus}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51,<6", "accelerate", "jinja2>=3.1"], check=False)
os.makedirs(OUT, exist_ok=True)
if not os.path.isfile(f"{KOBLEX}/experiments/source/statute.jsonl"):
    os.makedirs(os.path.dirname(KOBLEX), exist_ok=True)
    c = subprocess.run(["git", "clone", "-q", "https://github.com/daehuikim/KoBLEX", KOBLEX])
    assert c.returncode == 0, "조문 원본을 못 받았다. 오른쪽 설정에서 Internet 을 On 으로 켠다."
    subprocess.run(["git", "-C", KOBLEX, "checkout", "-q", "1a2d225be33a70ebf91e2b6369acf27551dcfbb4"], check=True)
if not FAKE:
    from huggingface_hub import snapshot_download
    log("모델 내려받는 중(처음엔 몇 분 걸린다)"); snapshot_download(GEN_MODEL, revision=GEN_REV)
os.environ["KORE_KOBLEX_DIR"] = KOBLEX
_ns = {}; exec(COMMON, _ns); ITEMS = _ns["ITEMS"]; N = len(ITEMS); NSH = (N + SHARD - 1) // SHARD
log(f"만들 글 {N}개(조문 하나 {sum(len(k) == 1 for _, k in ITEMS)}, 조문 둘 {sum(len(k) == 2 for _, k in ITEMS)}), 파일 {NSH}개")

# 2) 지난 실행에서 만든 것 가져오기: Add Input 으로 붙인 곳 어디에 있든 찾아서, 더 많이 든 쪽을 쓴다
def count(p):
    try: return len(json.load(open(p, encoding="utf-8")))
    except Exception: return -1
got = 0
for z in glob.glob(f"{INPUT}/**/v7_train.zip", recursive=True):
    with zipfile.ZipFile(z) as f: f.extractall(f"{WORK}/_old")
for p in glob.glob(f"{INPUT}/**/v7_train/part_[0-9][0-9][0-9][0-9].json", recursive=True) + glob.glob(f"{WORK}/_old/**/part_[0-9][0-9][0-9][0-9].json", recursive=True):
    dst = f"{OUT}/{os.path.basename(p)}"
    if count(p) > (count(dst) if os.path.isfile(dst) else -1):
        shutil.copyfile(p, dst); got += 1
shutil.rmtree(f"{WORK}/_old", ignore_errors=True)

# 3) 남은 파일을 GPU 수만큼 나눠 맡긴다
size = lambda s: min(SHARD, N - s * SHARD)
have = lambda s: max(0, count(f"{OUT}/part_{s:04d}.json")) if os.path.isfile(f"{OUT}/part_{s:04d}.json") else 0
total = lambda: sum(have(s) for s in range(NSH))
mine = [s for s in range(NSH) if have(s) < size(s)]
log(f"가져온 파일 {got}개, 지금까지 {total()}개. 남은 파일 {len(mine)}개, 일꾼 {NW}명")
open(f"{WORK}/kore_worker7.py", "w", encoding="utf-8").write(WORKER)
procs = []
for w in range(NW):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(w), KORE_OUT=OUT, KORE_KOBLEX_DIR=KOBLEX, KORE_WID=str(w),
               KORE_DEADLINE=str(T0 + MAX_SEC), KORE_SHARDS=",".join(map(str, mine[w::NW])), PYTHONUNBUFFERED="1")
    if mine[w::NW]:
        procs.append((w, subprocess.Popen([sys.executable, f"{WORK}/kore_worker7.py"], env=env, stdout=open(f"{WORK}/worker7_{w}.log", "w"), stderr=subprocess.STDOUT)))

# 4) 지켜보기: 5분마다 한 줄. 일꾼이 다 끝나면 묶음 파일을 만든다
def last(w):
    try: return open(f"{WORK}/worker7_{w}.log", encoding="utf-8", errors="replace").read().strip().split("\n")[-1][-160:]
    except Exception: return ""
tick = 0
while any(p.poll() is None for _, p in procs):
    time.sleep(2 if FAKE else 30); tick += 1
    if FAKE or tick % 10 == 0:
        log(f"전체 {total()}/{N} | " + " | ".join(last(w) for w, _ in procs))
for w, p in procs:
    if p.returncode != 0: log(f"일꾼 {w} 가 오류로 멈췄다. 마지막 줄: {last(w)}  (worker7_{w}.log 를 본다)")
with zipfile.ZipFile(f"{WORK}/v7_train.zip", "w", zipfile.ZIP_DEFLATED) as f:
    for p in sorted(glob.glob(f"{OUT}/part_*.json")): f.write(p, "v7_train/" + os.path.basename(p))
n = total()
ex = [t for p in sorted(glob.glob(f"{OUT}/part_*.json"))[:1] for t in list(json.load(open(p, encoding="utf-8")).items())[:3]]
for i, t in ex: log(f"보기 {i}: {t[:200]}")
log(f"지금까지 만든 글 {n}/{N}. " + ("다 만들었다. Output 의 v7_train.zip 을 내려받아 Documents/KORE_brev/kaggle/ 에 넣는다." if n >= N else "이 버전 Output 을 Add Input 으로 붙이고 다시 Save & Run All 을 누르면 이어서 한다. 급하면 지금 있는 v7_train.zip 만으로도 훈련할 수 있다."))
