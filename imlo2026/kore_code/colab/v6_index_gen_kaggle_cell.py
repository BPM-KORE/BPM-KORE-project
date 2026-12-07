# KORE v6 — 조문마다 "일반인이 이럴 때 묻는 질문" 3개 만들기 (Kaggle 무료 GPU용, 셀 하나)
# 쓰는 법: 오른쪽 설정에서 Accelerator = GPU T4 x2, Internet = On 으로 두고 오른쪽 위 Save Version → Save & Run All (Commit).
#          창을 닫아도 돈다. 끝나면 그 버전의 Output 에 v6_index/part_XXXX.json 과 v6_index.zip 이 생긴다.
# 이어 하기: 다 못 만들었으면 Add Input 으로 지난 버전의 Output(이 노트북)을 붙이고 다시 Save & Run All. 만든 것은 건너뛴다.
# 지시문·모델·조 순서는 11/21 Brev 시범(kore_k3_job.py의 S10)·Colab 판과 똑같다. 시험 질문은 여기 없다. 조문만 보고 만든다.
import os, sys, json, time, re, glob, shutil, subprocess, collections, random, zipfile

ME, PEOPLE = 0, 1        # 여럿이 나눠 돌릴 때만 고친다. 세 명이면 PEOPLE = 3 으로 두고 ME 를 0, 1, 2
MAX_HOURS = 10.5         # Kaggle 한 번 실행 한도가 12시간이라 그 전에 스스로 멈춘다(넘기면 결과가 안 남을 수 있다)

FAKE = os.environ.get("KORE_FAKE") == "1"
WORK = os.environ.get("KORE_WORK") or "/kaggle/working"
INPUT = os.environ.get("KORE_INPUT") or "/kaggle/input"
KOBLEX = os.environ.get("KORE_KOBLEX_DIR") or "/tmp/KoBLEX"
OUT = f"{WORK}/v6_index"; T0 = time.time(); SHARD = 2000
MAX_SEC = float(os.environ.get("KORE_MAX_SEC", MAX_HOURS * 3600))
GEN_MODEL, GEN_REV = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)

WORKER = r'''
import os, sys, json, time, re, gc, collections, random
FAKE = os.environ.get("KORE_FAKE") == "1"
OUT, KOBLEX, WID = os.environ["KORE_OUT"], os.environ["KORE_KOBLEX_DIR"], os.environ["KORE_WID"]
DEADLINE = float(os.environ["KORE_DEADLINE"]); MY = [int(x) for x in os.environ["KORE_SHARDS"].split(",") if x]
SHARD = 2000; T0 = time.time()
GEN_MODEL, GEN_REV = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
DONE_LAWS = ("대한민국헌법", "민법", "형법", "상법", "민사소송법", "형사소송법")
INDEX_PROMPT = (
    "다음은 대한민국 법령의 한 조문이다.\n"
    "법을 전혀 모르는 일반인이, 이 조문이 답이 되는 일을 겪었을 때 인터넷 상담 게시판이나 검색창에 올릴 법한 질문을 3개 써라.\n"
    "법률 용어, 법 이름, 조 번호는 쓰지 말고 평소 쓰는 말로 써라. 세 질문은 서로 다른 상황이어야 한다. "
    "한 줄에 하나씩, 번호나 설명 없이 질문만 출력하라.\n\n조문:\n{doc}"
)
def log(m): print(f"[일꾼 {WID} {time.time() - T0:6.0f}s] {m}", flush=True)
seen, DOCS, HIER = {}, [], []
for l in open(f"{KOBLEX}/experiments/source/statute.jsonl", encoding="utf-8"):
    if l.strip():
        r = json.loads(l); t = r["hierarchy"] + r["content"]
        if t not in seen:
            seen[t] = len(DOCS); DOCS.append(t); HIER.append(r["hierarchy"])
ART = re.compile(r"^(.*?)\s(\d+)조(?:\s+(\d+))?\s"); ART_DOCS = collections.defaultdict(list)
for i, h in enumerate(HIER):
    m = ART.match(h + " ")
    if m:
        ART_DOCS[(m.group(1), int(m.group(2)), int(m.group(3) or 0))].append(i)
todo = sorted(k for k in ART_DOCS if k[0] not in DONE_LAWS)
random.Random(20261121).shuffle(todo)                                   # Colab 판과 같은 순서, 같은 파일 번호
akey = lambda k: f"{k[0]}|{k[1]}|{k[2]}"
text = lambda k: "\n".join(DOCS[i] for i in ART_DOCS[k])[:1000]
if not FAKE:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEN_MODEL, revision=GEN_REV, padding_side="left")
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    try: model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, revision=GEN_REV, dtype=torch.float16)
    except TypeError: model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, revision=GEN_REV, torch_dtype=torch.float16)
    model = model.to("cuda").eval(); log("모델 올림")
CAP = [32]
def generate(docs):
    if FAKE:
        time.sleep(0.01)
        return [d[-30:].replace("\n", " ") + " 어떻게 해요\n신고는 언제까지\n벌금 나오나요" for d in docs]
    outs, st = [], 0
    while st < len(docs):
        n = len(docs[st]); bs = min(CAP[0], 32 if n <= 500 else 24 if n <= 800 else 16)   # 긴 조문은 적게 묶는다(T4 메모리)
        chats = [tok.apply_chat_template([{"role": "user", "content": INDEX_PROMPT.format(doc=d)}], tokenize=False, add_generation_prompt=True) for d in docs[st:st + bs]]
        try:
            enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                o = model.generate(**enc, max_new_tokens=150, do_sample=False, pad_token_id=tok.pad_token_id)
        except Exception as exc:
            if not any(w in str(exc).lower() for w in ("out of memory", "alloc")) or bs == 1: raise
            gc.collect(); torch.cuda.empty_cache(); CAP[0] = max(1, bs // 2); log(f"메모리 부족, 묶음을 줄인다: {CAP[0]}"); continue
        outs += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in o]
        st += len(chats)
    return outs
made = 0
for s in MY:
    part = todo[s * SHARD:(s + 1) * SHARD]; path = f"{OUT}/part_{s:04d}.json"
    G = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    left = [k for k in part if akey(k) not in G]
    left.sort(key=lambda k: -len(text(k)))                                 # 길이가 비슷한 것끼리 묶어 빠르게
    for st in range(0, len(left), 160):
        ks = left[st:st + 160]
        for k, t in zip(ks, generate([text(k) for k in ks])): G[akey(k)] = t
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

# 2) 지난 실행에서 만든 것 가져오기: Add Input 으로 붙인 곳 어디에 있든 part_XXXX.json 을 찾아, 더 많이 든 쪽을 쓴다
def count(p):
    try: return len(json.load(open(p, encoding="utf-8")))
    except Exception: return -1
got = 0
for z in glob.glob(f"{INPUT}/**/v6_index.zip", recursive=True):
    with zipfile.ZipFile(z) as f: f.extractall(f"{WORK}/_old")
for p in glob.glob(f"{INPUT}/**/part_[0-9][0-9][0-9][0-9].json", recursive=True) + glob.glob(f"{WORK}/_old/**/part_[0-9][0-9][0-9][0-9].json", recursive=True):
    dst = f"{OUT}/{os.path.basename(p)}"
    if count(p) > (count(dst) if os.path.isfile(dst) else -1):
        shutil.copyfile(p, dst); got += 1
shutil.rmtree(f"{WORK}/_old", ignore_errors=True)

# 3) 남은 파일을 GPU 수만큼 나눠 맡긴다 (조 목록은 일꾼과 똑같이 만든다)
seen, HIER = set(), []
for l in open(f"{KOBLEX}/experiments/source/statute.jsonl", encoding="utf-8"):
    if l.strip():
        r = json.loads(l); t = r["hierarchy"] + r["content"]
        if t not in seen: seen.add(t); HIER.append(r["hierarchy"])
ART = re.compile(r"^(.*?)\s(\d+)조(?:\s+(\d+))?\s"); arts = set()
for h in HIER:
    m = ART.match(h + " ")
    if m: arts.add((m.group(1), int(m.group(2)), int(m.group(3) or 0)))
DONE_LAWS = ("대한민국헌법", "민법", "형법", "상법", "민사소송법", "형사소송법")
N = len([k for k in arts if k[0] not in DONE_LAWS]); NSH = (N + SHARD - 1) // SHARD
size = lambda s: min(SHARD, N - s * SHARD)
have = lambda s: max(0, count(f"{OUT}/part_{s:04d}.json")) if os.path.isfile(f"{OUT}/part_{s:04d}.json") else 0
total = lambda: sum(have(s) for s in range(NSH))
mine = [s for s in range(NSH) if s % PEOPLE == ME and have(s) < size(s)]
log(f"만들 조 {N}개(파일 {NSH}개). 가져온 파일 {got}개, 지금까지 {total()}개. 내 몫으로 남은 파일 {len(mine)}개, 일꾼 {NW}명")
open(f"{WORK}/kore_worker.py", "w", encoding="utf-8").write(WORKER)
procs = []
for w in range(NW):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(w), KORE_OUT=OUT, KORE_KOBLEX_DIR=KOBLEX, KORE_WID=str(w),
               KORE_DEADLINE=str(T0 + MAX_SEC), KORE_SHARDS=",".join(map(str, mine[w::NW])), PYTHONUNBUFFERED="1")
    if mine[w::NW]:
        procs.append((w, subprocess.Popen([sys.executable, f"{WORK}/kore_worker.py"], env=env, stdout=open(f"{WORK}/worker_{w}.log", "w"), stderr=subprocess.STDOUT)))

# 4) 지켜보기: 5분마다 한 줄. 일꾼이 다 끝나면 묶음 파일을 만든다
def last(w):
    try: return open(f"{WORK}/worker_{w}.log", encoding="utf-8", errors="replace").read().strip().split("\n")[-1][-160:]
    except Exception: return ""
tick = 0
while any(p.poll() is None for _, p in procs):
    time.sleep(2 if FAKE else 30); tick += 1
    if FAKE or tick % 10 == 0:
        log(f"전체 {total()}/{N} | " + " | ".join(last(w) for w, _ in procs))
bad = [w for w, p in procs if p.returncode != 0]
for w in bad: log(f"일꾼 {w} 가 오류로 멈췄다. 마지막 줄: {last(w)}  (worker_{w}.log 를 본다)")
with zipfile.ZipFile(f"{WORK}/v6_index.zip", "w", zipfile.ZIP_DEFLATED) as f:
    for p in sorted(glob.glob(f"{OUT}/part_*.json")): f.write(p, "v6_index/" + os.path.basename(p))
n = total(); my_left = sum(size(s) - have(s) for s in range(NSH) if s % PEOPLE == ME)
log(f"지금까지 만든 조 {n}/{N}. 내 몫으로 남은 조 {my_left}개. " + ("내 몫은 다 만들었다. Output 의 v6_index.zip 을 내려받는다." if my_left == 0 else "이 버전 Output 을 Add Input 으로 붙이고 다시 Save & Run All 을 누르면 이어서 한다."))
