# KORE v5 단계 2 — 연습장(시험 문항과 안 겹치는 104문항)에서 v5 부품을 하나씩 잰다. 시험 문항은 건드리지 않는다.
# 단계 1 인스턴스의 디스크(~/kore_v5_step1)에 있는 Qwen3 8B 문서 임베딩을 다시 쓴다.
# 이 job은 "후보를 여러 길로 모으고, 모은 것을 재순위 모델로 모두 채점"까지만 한다. 어떤 조합이 좋은지는 Claude가 따로 계산한다.
# 결과: ~/kore_v5_step1/result_k2.json. 정답은 이 파일에 없다. 끊기면 다시 실행하면 이어서 한다.
import os, sys, json, time, re, gc, hashlib, subprocess, shutil, collections

FAKE = os.environ.get("KORE_FAKE") == "1"
OUT_DIR = os.environ.get("KORE_OUT_DIR") or os.path.expanduser("~/kore_v5_step1")
KOBLEX_DIR = os.environ.get("KORE_KOBLEX_DIR") or os.path.join(OUT_DIR, "KoBLEX")
MAX_SEC = float(os.environ.get("KORE_K2_MAX_SEC", 4.0 * 3600))     # 이 시간이 지나면 남은 단계는 건너뛴다
os.makedirs(OUT_DIR, exist_ok=True)
T0 = time.time()

def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)

if not FAKE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51,<6", "accelerate", "scikit-learn", "scipy",
                    "sentencepiece", "jinja2>=3.1"], check=False)
import numpy as np
try:
    import torch
    HAS_GPU = torch.cuda.is_available()
except Exception:
    torch = None; HAS_GPU = False
DEV_ = "cuda" if HAS_GPU else "cpu"
if not FAKE and not HAS_GPU:
    raise SystemExit("GPU가 없다.")
DT = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if HAS_GPU else None

QEMB8, QRR8, QRR06 = "Qwen/Qwen3-Embedding-8B", "Qwen/Qwen3-Reranker-8B", "Qwen/Qwen3-Reranker-0.6B"
GEN_MODEL, GEN_REV = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
TASK_A = "Given a web search query, retrieve relevant passages that answer the query"     # 단계 1과 같은 기본 지시문
TASK_B = "Given a layperson's everyday description of a legal situation written in Korean, retrieve the Korean statute provisions that govern the situation"
DEPTH, SUB_DEPTH, RERANK_CHARS, DOC_MAXLEN = 100, 50, 1500, 512
TAKE = {"q": 100, "qB": 50, "sub": 30, "rw": 30, "hop2": 30}      # 재순위에 올릴 깊이(길마다)
GROUND_DOCS, GROUND_CHARS = 8, 220

GROUND_PROMPT = (
    "아래는 일반인이 쓴 질문과, 그 질문으로 전문 문서 모음을 검색해 나온 문서 발췌 {n}개다. "
    "발췌 중에는 질문과 관계없는 것도 섞여 있다.\n"
    "질문에 답하는 데 관련 있는 발췌에서 쓰는 전문 용어를 골라, 같은 내용을 그 분야 전문가가 물을 법한 "
    "질문 한두 문장으로 다시 써라. 관계없는 발췌의 용어는 쓰지 마라. 다시 쓴 질문만 출력하라.\n\n"
    "질문: {q}\n\n발췌:\n{docs}\n\n전문가 질문:"
)
SUB_PROMPT = (
    "다음은 법을 모르는 일반인이 쓴 글이다. 이 글에 답하려면 대한민국 법령에서 찾아봐야 할 쟁점을 1~3개로 나눠라. "
    "쟁점마다, 그 내용을 정한 법령 조문을 찾기 위한 검색 질의를 한 줄씩 써라. "
    "질의는 법령에서 쓸 법한 용어로 쓰되 법 이름과 조 번호는 쓰지 마라. 쟁점이 하나면 한 줄만 써라. "
    "번호나 설명 없이 질의만 출력하라.\n\n글: {q}"
)
HOP2_PROMPT = (
    "아래는 일반인이 쓴 질문과, 지금까지 찾은 법령 조문 {n}개다.\n"
    "이 조문들만으로 질문에 다 답하기에 모자란 내용이 있으면, 그 모자란 내용을 정한 다른 조문을 찾기 위한 검색 질의를 한 줄 써라. "
    "모자란 내용이 없으면 질문의 가장 중요한 쟁점을 법령 용어로 다시 쓴 검색 질의를 한 줄 써라. "
    "법 이름과 조 번호는 쓰지 마라. 질의 한 줄만 출력하라.\n\n질문: {q}\n\n찾은 조문:\n{docs}\n\n검색 질의:"
)

QSETS = json.loads(r'''__QSETS_JSON__''')
SETS = {s: [(x["qid"], x["text"]) for x in QSETS[s]] for s in QSETS}
LAY = [s for s in SETS if s.endswith("lay")]

OUT_JSON = os.path.join(OUT_DIR, "result_k2.json")
GEN = {}
KEYS = ("meta", "status", "src", "sim", "gen", "rr8", "rr8B", "rr06", "secs")
RES = {k: {} for k in KEYS}
if os.path.isfile(OUT_JSON):
    try:
        RES = json.load(open(OUT_JSON, encoding="utf-8")); log(f"이전 결과를 읽었다. 이어서 한다: {RES.get('status')}")
    except Exception:
        log("이전 결과 파일을 못 읽어 처음부터 한다")
for k in KEYS:
    RES.setdefault(k, {})
RES["status"] = {k: v for k, v in RES["status"].items() if v.startswith("ok")}     # 실패·건너뜀은 다시 한다

def save():
    tmp = OUT_JSON + ".tmp"
    json.dump(RES, open(tmp, "w", encoding="utf-8"), ensure_ascii=False); os.replace(tmp, OUT_JSON)

def cell(key, s, qid):
    return RES[key].setdefault(s, {}).setdefault(qid, {})

def free_gpu():
    gc.collect()
    if HAS_GPU:
        torch.cuda.empty_cache()

NEEDS = {"S2_gen_sub_rewrite": ("S1_embed_base",), "S3_embed_gen": ("S2_gen_sub_rewrite",),
         "S4_rr8_base": ("S1_embed_base",), "S5_gen_hop2": ("S4_rr8_base",),
         "S6_expand": ("S3_embed_gen", "S5_gen_hop2"), "S7_rr8_rest": ("S6_expand",),
         "S8_rr06": ("S6_expand",), "S9_rr8_taskB": ("S1_embed_base",)}

def stage(name, fn):
    if RES["status"].get(name, "").startswith("ok"):
        log(f"{name} 이미 끝남"); return
    miss = [d for d in NEEDS.get(name, ()) if not RES["status"].get(d, "").startswith("ok")]
    if miss:
        RES["status"][name] = "skip 앞 단계 미완: " + ",".join(miss); save(); log(f"{name} 건너뜀(앞 단계 미완 {miss})"); return
    if time.time() - T0 > MAX_SEC:
        RES["status"][name] = "skip 시간 상한"; save(); log(f"{name} 건너뜀(시간 상한)"); return
    t = time.time()
    try:
        fn(); RES["status"][name] = f"ok {time.time() - t:.0f}s"
    except Exception as exc:
        import traceback; traceback.print_exc()
        RES["status"][name] = f"fail {type(exc).__name__}: {str(exc)[:200]}"
    finally:
        GEN.clear()          # 실패해도 생성 모델(8GB)을 GPU에 남기지 않는다
    RES["secs"][name] = round(RES["secs"].get(name, 0) + time.time() - t, 1)
    save(); log(f"{name} {RES['status'][name]}"); free_gpu()

# ----------------------------- 말뭉치와 조문 연결 -----------------------------
if not os.path.isfile(os.path.join(KOBLEX_DIR, "experiments/source/statute.jsonl")):
    subprocess.run(["git", "clone", "-q", "https://github.com/daehuikim/KoBLEX", KOBLEX_DIR], check=True)
    subprocess.run(["git", "-C", KOBLEX_DIR, "checkout", "-q", "__KOBLEX_COMMIT__"], check=True)
_seen, DOCS, HIER = {}, [], []
for _l in open(os.path.join(KOBLEX_DIR, "experiments/source/statute.jsonl"), encoding="utf-8"):
    if _l.strip():
        _r = json.loads(_l); _t = _r["hierarchy"] + _r["content"]
        if _t not in _seen:
            _seen[_t] = len(DOCS); DOCS.append(_t); HIER.append(_r["hierarchy"])
del _seen
ND = len(DOCS)
DOC_SHA = hashlib.sha256("\n".join(DOCS).encode("utf-8")).hexdigest()
_ART = re.compile(r"^(.*?)\s(\d+)조(?:\s+(\d+))?\s")
_REF = re.compile(r"(?:「([^」]{2,60})」\s*|(법|영|같은 법|동법)\s*)?제(\d+)조(?:의(\d+))?")
AKEY, ART_DOCS = [], collections.defaultdict(list)
for _i, _h in enumerate(HIER):
    _m = _ART.match(_h + " ")
    _k = (_m.group(1), int(_m.group(2)), int(_m.group(3) or 0)) if _m else None
    AKEY.append(_k)
    if _k:
        ART_DOCS[_k].append(_i)
CITES, CITED_BY = {}, collections.defaultdict(list)       # 문서 → 인용한 조, 조 → 그 조를 인용한 문서
for _i, _k in enumerate(AKEY):
    if not _k:
        continue
    _law = _k[0]; _base = re.sub(r"\s*시행(령|규칙)$", "", _law); _out = []
    for _q, _kind, _a, _s in _REF.findall(DOCS[_i][len(HIER[_i]):]):
        _tl = _q.strip() if _q else (_base if _kind in ("법", "같은 법", "동법") else (_base + " 시행령" if _kind == "영" else _law))
        _key = (_tl, int(_a), int(_s or 0))
        if _key != _k and _key in ART_DOCS and _key not in _out:
            _out.append(_key)
    if _out:
        CITES[_i] = _out
        for _key in _out:
            CITED_BY[_key].append(_i)
RES["meta"].update({"n_docs": ND, "doc_sha256": DOC_SHA, "fake": FAKE, "task_a": TASK_A, "task_b": TASK_B, "take": TAKE,
                    "models": {"qemb8": QEMB8, "qrr8": QRR8, "qrr06": QRR06, "gen": f"{GEN_MODEL}@{GEN_REV}"},
                    "gpu": torch.cuda.get_device_name(0) if HAS_GPU else "cpu", "dtype": str(DT),
                    "n_queries": {s: len(v) for s, v in SETS.items()}, "docs_with_cites": len(CITES)})
log(f"문서 {ND}개, 인용이 풀린 문서 {len(CITES)}개, 질문 {RES['meta']['n_queries']}, GPU {RES['meta']['gpu']}")
save()

def follow(seeds, cap=60):
    """고른 조문에서 따라가기: 같은 조의 다른 항·호(가까운 것부터 10개), 인용한 조(조마다 앞 3개 문서, 4개 조까지), 이 조를 인용한 문서(6개)."""
    out = []
    def add(i):
        if i not in out and i not in seeds:
            out.append(i)
    for d in seeds:
        k = AKEY[d]
        if not k:
            continue
        for i in sorted(ART_DOCS[k], key=lambda x: abs(x - d))[:11]:
            add(i)
        for key in CITES.get(d, [])[:4]:
            for i in ART_DOCS[key][:3]:
                add(i)
        for i in CITED_BY.get(k, [])[:6]:
            add(i)
    return out[:cap]

def fake_vec(t, dim=64, salt=17):
    v = np.zeros(dim, dtype=np.float32)
    for i in range(len(t) - 1):
        v[(ord(t[i]) * salt + ord(t[i + 1])) % dim] += 1.0
    return v / (np.linalg.norm(v) or 1.0)

def load_model(cls, name, **kw):
    try:
        return cls.from_pretrained(name, dtype=DT, **kw)
    except TypeError:
        return cls.from_pretrained(name, torch_dtype=DT, **kw)

# ----------------------------- Qwen3 8B 임베딩 -----------------------------
class Emb8:
    def __init__(self):
        path = os.path.join(OUT_DIR, "docs_qemb8.npy")
        if not os.path.isfile(path):
            raise RuntimeError("docs_qemb8.npy가 없다. 단계 1의 디스크가 아니다. 문서 임베딩을 다시 만들면 3시간이 든다. 멈추고 사용자에게 알린다.")
        M = np.load(path, mmap_mode="r")
        assert M.shape[0] == ND, (M.shape, ND)
        if FAKE:
            self.M = np.asarray(M, dtype=np.float32); return
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(QEMB8, padding_side="left")
        self.model = load_model(AutoModel, QEMB8).to(DEV_).eval()
        self.M = torch.from_numpy(np.ascontiguousarray(M)).to(DEV_)

    def encode(self, texts, task):
        if FAKE:
            return np.stack([fake_vec(t, salt=17 if task == TASK_A else 23) for t in texts])
        out = []
        for st in range(0, len(texts), 8):
            enc = self.tok([f"Instruct: {task}\nQuery:{t}" for t in texts[st:st + 8]], padding=True, truncation=True,
                           max_length=DOC_MAXLEN, return_tensors="pt").to(DEV_)
            with torch.inference_mode():
                e = torch.nn.functional.normalize(self.model(**enc).last_hidden_state[:, -1].float(), dim=-1).half()
            out.append(e)
        return torch.cat(out)

    def top(self, Q, k):
        if FAKE:
            sc = Q.astype(np.float32) @ self.M.T
            idx = np.argsort(-sc, axis=1, kind="stable")[:, :k]
            return idx.tolist(), np.take_along_axis(sc, idx, 1).tolist()
        v, i = torch.topk((Q @ self.M.T).float(), k, dim=1)
        return i.cpu().tolist(), v.cpu().tolist()

    def search(self, items, task, k):
        """items: [(set, qid, 이름, 글)] → RES['src'][set][qid][이름] = 문서 번호들."""
        todo = [(s, q, n, t) for s, q, n, t in items if n not in cell("src", s, q)]
        for st in range(0, len(todo), 64):
            part = todo[st:st + 64]
            ids, sims = self.top(self.encode([t for *_, t in part], task), k)
            for (s, q, n, _), i, v in zip(part, ids, sims):
                cell("src", s, q)[n] = [int(x) for x in i]
                if n in ("q", "qB"):
                    cell("sim", s, q)[n] = [round(float(x), 4) for x in v]
        save()

    def neighbors(self, seeds, k=10):
        if not seeds:
            return []
        Q = self.M[seeds] if not FAKE else self.M[seeds]
        ids, _ = self.top(Q, k + 1)
        out = []
        for row in ids:
            for i in row:
                if i not in seeds and i not in out:
                    out.append(int(i))
        return out

    def close(self):
        self.__dict__.clear(); free_gpu()

# ----------------------------- 생성 모델 -----------------------------
def load_gen():
    if FAKE or GEN:
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEN_MODEL, revision=GEN_REV, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    GEN.update(tok=tok, model=load_model(AutoModelForCausalLM, GEN_MODEL, revision=GEN_REV).to(DEV_).eval())

def generate(prompts, cap, bs=16):
    if FAKE:
        return [p.split("글: ")[-1].split("질문: ")[-1].split("\n")[0][:40] + " 신고 기한\n과태료 부과 기준" for p in prompts]
    load_gen(); tok, model, outs = GEN["tok"], GEN["model"], []
    for st in range(0, len(prompts), bs):
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts[st:st + bs]]
        enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV_)
        with torch.inference_mode():
            o = model.generate(**enc, max_new_tokens=cap, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in o]
    return outs

def parse_lines(text, n=3):
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip() for ln in (text or "").split("\n")]
    out = []
    for ln in lines:
        if len(ln) >= 5 and ln not in out:
            out.append(ln)
    return out[:n]

# ----------------------------- Qwen3 재순위 -----------------------------
class Reranker:
    def __init__(self, name):
        self.name, self.bs = name, (8 if "8B" in name else 32)
        if FAKE:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = load_model(AutoModelForCausalLM, name).to(DEV_).eval()
        self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        prefix = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
                  'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.pre, self.suf = self.tok.encode(prefix, add_special_tokens=False), self.tok.encode(suffix, add_special_tokens=False)
        RES["meta"][name.split("/")[-1] + "_yes_no"] = [int(self.yes), int(self.no)]

    def _score(self, q, idx, task):
        if FAKE:
            return [len(set(q) & set(DOCS[i][:80])) / 20.0 + (0.01 if task == TASK_B else 0.0) for i in idx]
        tok, model = self.tok, self.model
        texts = [f"<Instruct>: {task}\n<Query>: {q}\n<Document>: {DOCS[i][:RERANK_CHARS]}" for i in idx]
        enc = tok(texts, padding=False, truncation="longest_first", return_attention_mask=False, max_length=2048 - len(self.pre) - len(self.suf))
        enc["input_ids"] = [self.pre + x + self.suf for x in enc["input_ids"]]
        batch = tok.pad(enc, padding=True, return_tensors="pt").to(DEV_)
        with torch.inference_mode():
            if hasattr(model, "model") and hasattr(model, "lm_head"):
                lg = model.lm_head(model.model(**batch, use_cache=False).last_hidden_state[:, -1, :]).float()
            else:
                lg = model(**batch, use_cache=False).logits[:, -1, :].float()
        two = torch.stack([lg[:, self.no], lg[:, self.yes]], dim=1)
        return torch.nn.functional.log_softmax(two, dim=1)[:, 1].exp().cpu().tolist()

    def run(self, key, jobs, task, label):
        """jobs: [(set, qid, 질문, [문서 번호])] → RES[key][set][qid][문서 번호] = 점수. 이미 있는 점수는 건너뛴다."""
        total = sum(1 for s, qid, q, idx in jobs for i in idx if str(i) not in cell(key, s, qid)); done = 0; t = time.time()
        for n, (s, qid, q, idx) in enumerate(jobs, 1):
            sc = cell(key, s, qid)
            todo = sorted([i for i in dict.fromkeys(idx) if str(i) not in sc], key=lambda i: -len(DOCS[i]))
            st = 0
            while st < len(todo):
                part = todo[st:st + self.bs]
                try:
                    vals = self._score(q, part, task)
                except Exception as exc:
                    if FAKE or not any(w in str(exc).lower() for w in ("out of memory", "alloc")) or self.bs == 1:
                        raise
                    free_gpu(); self.bs = max(1, self.bs // 2); log(f"메모리 부족, 재순위 묶음을 줄인다: {self.bs}"); continue
                for i, v in zip(part, vals):
                    sc[str(i)] = round(float(v), 7)
                st += len(part); done += len(part)
            if n % 10 == 0 or n == len(jobs):
                save(); log(f"{label} {n}/{len(jobs)}문항, 문서 {done}/{total}, {done / max(1e-9, time.time() - t):.1f}개/초")

    def close(self):
        self.__dict__.clear(); free_gpu()

def top_by(key, s, qid, cands, k):
    sc = RES[key].get(s, {}).get(qid, {})
    pos = {d: n for n, d in enumerate(cands)}
    return sorted([d for d in cands if str(d) in sc], key=lambda d: (-sc[str(d)], pos[d]))[:k]

def union(s, qid):
    r = cell("src", s, qid); out = []
    for name, ids in r.items():
        kind = "sub" if name.startswith("sub") else name
        for i in ids[:TAKE.get(kind, len(ids))]:
            if i not in out:
                out.append(i)
    return out

# ----------------------------- 단계 -----------------------------
def s1_embed_base():
    e = Emb8()
    e.search([(s, qid, "q", q) for s in SETS for qid, q in SETS[s]], TASK_A, DEPTH)
    e.search([(s, qid, "qB", q) for s in LAY for qid, q in SETS[s]], TASK_B, DEPTH)
    e.close()

def s2_gen1():
    for kind, cap in (("sub", 140), ("rw", 160)):
        jobs = []
        for s in LAY:
            for qid, q in SETS[s]:
                if kind in cell("gen", s, qid):
                    continue
                if kind == "sub":
                    jobs.append((s, qid, SUB_PROMPT.format(q=q)))
                else:
                    top = cell("src", s, qid)["q"][:GROUND_DOCS]
                    docs = "\n".join(f"[{m}] {DOCS[i][:GROUND_CHARS]}" for m, i in enumerate(top, 1))
                    jobs.append((s, qid, GROUND_PROMPT.format(n=len(top), q=q, docs=docs)))
        for st in range(0, len(jobs), 32):
            part = jobs[st:st + 32]
            for (s, qid, _), txt in zip(part, generate([p for *_, p in part], cap)):
                cell("gen", s, qid)[kind] = txt
            save(); log(f"생성 {kind} {min(st + 32, len(jobs))}/{len(jobs)}")
    GEN.clear(); free_gpu()

def s3_embed_gen():
    e = Emb8(); items = []
    for s in LAY:
        for qid, q in SETS[s]:
            g = cell("gen", s, qid)
            for m, t in enumerate(parse_lines(g.get("sub")), 1):
                items.append((s, qid, f"sub{m}", t))
            if (g.get("rw") or "").strip():
                items.append((s, qid, "rw", g["rw"].strip()))
    e.search(items, TASK_A, SUB_DEPTH); e.close()

def s4_rr8_base():
    r = Reranker(QRR8)
    jobs = [(s, qid, q, cell("src", s, qid)["q"][:(TAKE["q"] if s in LAY else 20)]) for s in SETS for qid, q in SETS[s]]
    r.run("rr8", sorted(jobs, key=lambda j: j[0] not in LAY), TASK_A, "8B 재순위(기본 후보)"); r.close()

def s5_gen_hop2():
    jobs = []
    for s in LAY:
        for qid, q in SETS[s]:
            if "hop2" in cell("gen", s, qid):
                continue
            top = top_by("rr8", s, qid, cell("src", s, qid)["q"][:TAKE["q"]], 3)
            docs = "\n".join(f"[{m}] {DOCS[i][:400]}" for m, i in enumerate(top, 1))
            jobs.append((s, qid, HOP2_PROMPT.format(n=len(top), q=q, docs=docs)))
    for st in range(0, len(jobs), 16):
        part = jobs[st:st + 16]
        for (s, qid, _), txt in zip(part, generate([p for *_, p in part], 80)):
            cell("gen", s, qid)["hop2"] = txt
        save()
    GEN.clear(); free_gpu()

def s6_expand():
    e = Emb8(); items = []
    for s in LAY:
        for qid, q in SETS[s]:
            ln = parse_lines(cell("gen", s, qid).get("hop2"), 1)
            if ln:
                items.append((s, qid, "hop2", ln[0]))
    e.search(items, TASK_A, SUB_DEPTH)
    for s in LAY:
        for qid, q in SETS[s]:
            r = cell("src", s, qid)
            base = r["q"][:TAKE["q"]]
            if "nbr" not in r:
                r["nbr"] = e.neighbors(top_by("rr8", s, qid, base, 3), 10)       # 고른 조문과 임베딩이 닮은 조문
            if "follow" not in r:
                r["follow"] = follow(top_by("rr8", s, qid, base, 5))             # 같은 조·인용 조문 따라가기
    save(); e.close()

def s7_rr8_rest():
    r = Reranker(QRR8)
    r.run("rr8", [(s, qid, q, union(s, qid)) for s in LAY for qid, q in SETS[s]], TASK_A, "8B 재순위(모은 후보 전부)"); r.close()

def s8_rr06():
    r = Reranker(QRR06)
    jobs = [(s, qid, q, union(s, qid) if s in LAY else cell("src", s, qid)["q"][:20]) for s in SETS for qid, q in SETS[s]]
    r.run("rr06", jobs, TASK_A, "0.6B 재순위"); r.close()

def s9_rr8_taskb():
    r = Reranker(QRR8)
    r.run("rr8B", [(s, qid, q, cell("src", s, qid)["q"][:TAKE["q"]]) for s in LAY for qid, q in SETS[s]], TASK_B, "8B 재순위(맞춤 지시문)"); r.close()

stage("S1_embed_base", s1_embed_base)
stage("S2_gen_sub_rewrite", s2_gen1)
stage("S3_embed_gen", s3_embed_gen)
stage("S4_rr8_base", s4_rr8_base)
stage("S5_gen_hop2", s5_gen_hop2)
stage("S6_expand", s6_expand)
stage("S7_rr8_rest", s7_rr8_rest)
stage("S8_rr06", s8_rr06)
stage("S9_rr8_taskB", s9_rr8_taskb)
RES["meta"]["seconds_total"] = round(sum(RES["secs"].values()), 1)
RES["meta"]["union_size_mean"] = round(sum(len(union(s, qid)) for s in LAY for qid, _ in SETS[s]) / max(1, sum(len(SETS[s]) for s in LAY)), 1)
save()
log("단계: " + json.dumps(RES["status"], ensure_ascii=False))
log(f"끝: {OUT_JSON} ({os.path.getsize(OUT_JSON) / 1e6:.1f}MB), 질문당 모은 후보 평균 {RES['meta']['union_size_mean']}개")
