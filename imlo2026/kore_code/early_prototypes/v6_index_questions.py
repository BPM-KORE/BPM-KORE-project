# Extracted verbatim from the single code cell of notebooks/v6_index_questions.ipynb (Colab/Kaggle notebook).
# KORE v6 — 조문마다 "일반인이 이럴 때 묻는 질문" 3개 만들기 (무료 Colab T4용, 셀 하나)
# 쓰는 법: 런타임 유형을 T4 GPU로 바꾸고 "모두 실행". Drive 연결을 허용한다. 끊기면 다시 "모두 실행"하면 이어서 한다.
# 결과: 내 드라이브/KORE_results/v6_index/part_XXXX.json (조 2,000개마다 파일 하나)
# 지시문과 모델은 11/21 Brev 시범(kore_k3_job.py의 S10)과 똑같다. 시험 질문은 여기 없다. 조문만 보고 만든다.
import os, sys, json, time, re, gc, glob, subprocess, collections
FAKE = os.environ.get("KORE_FAKE") == "1"
OUT = os.environ.get("KORE_IDX_DIR") or "/content/drive/MyDrive/KORE_results/v6_index"
KOBLEX = os.environ.get("KORE_KOBLEX_DIR") or "/content/KoBLEX"
MAX_SEC = float(os.environ.get("KORE_MAX_SEC", 11.5 * 3600)); SHARD = 2000; T0 = time.time()
GEN_MODEL, GEN_REV = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
DONE_LAWS = ("대한민국헌법", "민법", "형법", "상법", "민사소송법", "형사소송법")      # Brev 시범에서 이미 만든 법
INDEX_PROMPT = (
    "다음은 대한민국 법령의 한 조문이다.\n"
    "법을 전혀 모르는 일반인이, 이 조문이 답이 되는 일을 겪었을 때 인터넷 상담 게시판이나 검색창에 올릴 법한 질문을 3개 써라.\n"
    "법률 용어, 법 이름, 조 번호는 쓰지 말고 평소 쓰는 말로 써라. 세 질문은 서로 다른 상황이어야 한다. "
    "한 줄에 하나씩, 번호나 설명 없이 질문만 출력하라.\n\n조문:\n{doc}"
)
def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
if not FAKE:
    from google.colab import drive
    drive.mount("/content/drive")
    import torch
    assert torch.cuda.is_available(), "GPU가 없다. 런타임 → 런타임 유형 변경 → T4 GPU"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51,<6", "accelerate", "jinja2>=3.1"], check=False)
os.makedirs(OUT, exist_ok=True)
if not os.path.isfile(f"{KOBLEX}/experiments/source/statute.jsonl"):
    subprocess.run(["git", "clone", "-q", "https://github.com/daehuikim/KoBLEX", KOBLEX], check=True)
    subprocess.run(["git", "-C", KOBLEX, "checkout", "-q", "1a2d225be33a70ebf91e2b6369acf27551dcfbb4"], check=True)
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
# 만드는 순서: 조를 무작위로 섞는다(시드 고정). 다 못 만들고 끊어도 모든 법에서 고르게 만든 표본이 되게 하려는 것이다.
import random
todo = sorted(k for k in ART_DOCS if k[0] not in DONE_LAWS)
random.Random(20261121).shuffle(todo)
akey = lambda k: f"{k[0]}|{k[1]}|{k[2]}"
log(f"문서 {len(DOCS)}개, 만들 조 {len(todo)}개(법 {len(set(k[0] for k in todo))}개), 저장 {OUT}")

def load_gen():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEN_MODEL, revision=GEN_REV, padding_side="left")
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    try: model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, revision=GEN_REV, dtype=torch.float16)
    except TypeError: model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, revision=GEN_REV, torch_dtype=torch.float16)
    return tok, model.to("cuda").eval()

BS = [32]
def generate(tok, model, prompts):
    if FAKE:
        return [p.rstrip().split("\n")[-1][-30:] + " 어떻게 해요\n신고는 언제까지\n벌금 나오나요" for p in prompts]
    outs, st = [], 0
    while st < len(prompts):
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts[st:st + BS[0]]]
        try:
            enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                o = model.generate(**enc, max_new_tokens=150, do_sample=False, pad_token_id=tok.pad_token_id)
        except Exception as exc:
            if not any(w in str(exc).lower() for w in ("out of memory", "alloc")) or BS[0] == 1: raise
            gc.collect(); torch.cuda.empty_cache(); BS[0] = max(1, BS[0] // 2); log(f"메모리 부족, 묶음을 줄인다: {BS[0]}"); continue
        outs += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in o]
        st += len(chats)
    return outs

tok = model = None; made = 0
for sh in range(0, len(todo), SHARD):
    part = todo[sh:sh + SHARD]; path = f"{OUT}/part_{sh // SHARD:04d}.json"
    G = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    left = [k for k in part if akey(k) not in G]
    if not left:
        continue
    if tok is None and not FAKE:
        log("모델 올리는 중(처음엔 몇 분 걸린다)"); tok, model = load_gen()
    left.sort(key=lambda k: -sum(len(DOCS[i]) for i in ART_DOCS[k]))            # 길이가 비슷한 것끼리 묶어 빠르게
    for st in range(0, len(left), 160):
        ks = left[st:st + 160]
        outs = generate(tok, model, [INDEX_PROMPT.format(doc="\n".join(DOCS[i] for i in ART_DOCS[k])[:1000]) for k in ks])
        for k, t in zip(ks, outs): G[akey(k)] = t
        tmp = path + ".tmp"; json.dump(G, open(tmp, "w", encoding="utf-8"), ensure_ascii=False); os.replace(tmp, path)
        made += len(ks); done_all = sh + len(G)
        log(f"파일 {sh // SHARD:04d}: {len(G)}/{len(part)} | 전체 {done_all}/{len(todo)} | 이번 실행 {made}개, {made / max(1, time.time() - T0) * 3600:.0f}개/시간")
        if time.time() - T0 > MAX_SEC: break
    if time.time() - T0 > MAX_SEC: break
n = sum(len(json.load(open(f, encoding="utf-8"))) for f in glob.glob(f"{OUT}/part_*.json"))
log(f"지금까지 만든 조 {n}/{len(todo)}. " + ("다 만들었다." if n >= len(todo) else "끊기거나 멈추면 다시 '모두 실행'을 누른다."))

