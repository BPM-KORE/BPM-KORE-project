# ============================= v7: 재순위 모델 가르치기 =============================
# 규칙은 KORE_v7_사전지정_2026-11-21.md. 교재는 조문만 보고 만든 글이다. 시험 질문의 정답은 이 파일에도 교재에도 없다.
K3_JSON = os.path.join(OUT_DIR, "result_k3.json")
if not os.path.isfile(K3_JSON):
    raise SystemExit("result_k3.json이 없다. 단계 3을 돈 디스크가 아니다. 멈추고 사용자에게 알린다.")
K3 = json.load(open(K3_JSON, encoding="utf-8"))
assert K3["meta"]["doc_sha256"] == DOC_SHA, "result_k3.json의 말뭉치가 지금 말뭉치와 다르다"
K3SRC = K3["src"]["klay"]; K3TAKE = K3["meta"]["take"]
TINY = os.environ.get("KORE_TINY_RR")                      # 시험용 작은 모델 폴더(진짜 실행에서는 안 쓴다)
REAL_RR = (not FAKE) or bool(TINY)
if REAL_RR:
    import peft                                            # 설치가 안 됐으면 훈련 전에(지금) 멈춘다
TRAIN_SEC = float(os.environ.get("KORE_K7_TRAIN_SEC", 6000))      # 훈련 100분
SEED, LR, WARM, GROUP, TRAIN_MAXLEN, N_VAL, N_VAL_USE, N_MINE = 20261122, 1e-4, 30, 4, 768, 300, 200, 10 ** 9
ADIR, TFILE = os.path.join(OUT_DIR, "adapter_k7"), os.path.join(OUT_DIR, "train_k7.json")
BAD = re.compile(r"제\s?\d+\s?조|조문|법률 ?용어|일반인")
LAW_NAMES = sorted({k[0] for k in ART_DOCS})               # 법 이름이 들어간 글은 뺀다
OOM = lambda exc: any(w in str(exc).lower() for w in ("out of memory", "alloc"))

def _k(a):
    law, n, s = a.rsplit("|", 2); return (law, int(n), int(s))

def _akey(k):
    return f"{k[0]}|{k[1]}|{k[2]}"

def clean(t, keys):
    t = re.sub(r"\s+", " ", t or "").strip()
    if not (15 <= len(t) <= 400) or BAD.search(t) or any(l in t for l in LAW_NAMES):
        return None
    return t

def union3(qid):
    out = []
    for name, ids in K3SRC[qid].items():
        kind = "sub" if name.startswith("sub") else name
        for i in ids[:K3TAKE.get(kind, len(ids))]:
            if i not in out:
                out.append(i)
    return out

def t1_build_train():
    """교재 모으기: Kaggle에서 만든 긴 글·두 조문 글 + 이미 있는 짧은 질문(전체의 4분의 1)."""
    for z in ("v7_train.zip", "v6_index.zip"):
        zp = os.path.join(OUT_DIR, z)
        if os.path.isfile(zp):
            with zipfile.ZipFile(zp) as f:
                for nm in f.namelist():
                    if re.fullmatch(r"(v7_train|v6_index)/part_\d{4}\.json", nm):
                        f.extract(nm, OUT_DIR)
    rng = random.Random(SEED); longs, shorts, raw_long = [], [], 0
    for p in sorted(glob.glob(os.path.join(OUT_DIR, "v7_train", "part_*.json"))):
        for i, t in json.load(open(p, encoding="utf-8")).items():
            raw_long += 1
            try:
                keys = tuple(_k(a) for a in i[2:].split("+"))
            except Exception:
                continue
            t = clean(t, keys) if all(k in ART_DOCS for k in keys) else None
            if t:
                longs.append({"q": t, "arts": [_akey(k) for k in keys], "kind": i[0]})
    if os.path.isfile(os.path.join(OUT_DIR, "v7_train.zip")) and not longs:
        raise RuntimeError(f"v7_train.zip은 있는데 긴 글을 하나도 못 읽었다(읽은 원문 {raw_long}개). 압축 안의 폴더 이름이 v7_train/part_0000.json 꼴인지 본다")
    G = dict(K3.get("idx", {}).get("gen", {}))
    for p in sorted(glob.glob(os.path.join(OUT_DIR, "v6_index", "part_*.json"))):
        G.update(json.load(open(p, encoding="utf-8")))
    for a in sorted(G):
        try:
            k = _k(a)
        except Exception:
            continue
        if k in ART_DOCS:
            for ln in parse_lines(G[a], 3):
                t = clean(ln, (k,))
                if t:
                    shorts.append({"q": t, "arts": [a], "kind": "k"})
    longs.sort(key=lambda d: (d["kind"], d["arts"])); rng.shuffle(longs); rng.shuffle(shorts)
    n_short = len(longs) // 3 if longs else min(len(shorts), 8000)
    data = longs + shorts[:n_short]; rng.shuffle(data)
    if len(data) < 1000:
        raise RuntimeError(f"교재가 {len(data)}개뿐이다")
    json.dump(data, open(TFILE, "w", encoding="utf-8"), ensure_ascii=False)
    RES["train"]["counts"] = {"kaggle_raw": raw_long, "long_single": sum(d["kind"] == "s" for d in longs), "long_pair": sum(d["kind"] == "p" for d in longs),
                              "short_pool": len(shorts), "short_used": min(n_short, len(shorts)), "total": len(data)}
    log(f"교재: {RES['train']['counts']}")

LAWN = collections.defaultdict(list)
for _kk, _dd in ART_DOCS.items():
    LAWN[(_kk[0], _kk[1])] += _dd

def near(k):
    """오답으로 쓰면 안 되는 문서: 같은 조, 앞뒤 두 조, 인용으로 이어진 조(이것들도 답일 수 있다)."""
    out = set()
    for d in range(-2, 3):
        out.update(LAWN.get((k[0], k[1] + d), ()))
    out.update(CITED_BY.get(k, ()))
    for i in ART_DOCS[k]:
        for key in CITES.get(i, ()):
            out.update(ART_DOCS[key])
    return out

def t2_mine():
    """글마다 정답 문서(그 조에서 글과 가장 가까운 문서)와 헷갈리는 오답 문서(8B 상위 40 중 가까운 조가 아닌 것)를 정한다."""
    data = json.load(open(TFILE, encoding="utf-8")); e = Emb8(); n = min(len(data), N_MINE)
    for st in range(0, n, 256):
        part = [(j, data[j]) for j in range(st, min(st + 256, n)) if "docs" not in data[j]]
        if not part:
            continue
        Q = e.encode([d["q"] for _, d in part], TASK_A, bs=16)
        ids, _ = e.top(Q, 40)
        for row_n, ((j, d), row) in enumerate(zip(part, ids)):
            arts = [_k(a) for a in d["arts"]]; own = set().union(*[near(k) for k in arts]); pos = []
            for k in arts:
                c = ART_DOCS[k]
                if FAKE:
                    b = int(np.argmax(np.asarray(Q[row_n], dtype=np.float32) @ e.M[c].T))
                else:
                    b = int((Q[row_n:row_n + 1] @ e.M[c].T).float().argmax().item())
                pos.append(int(c[b]))
            neg = [int(i) for i in row if i not in own]
            random.Random(SEED * 1000 + j).shuffle(neg)
            d["npos"] = len(pos); d["docs"] = pos + neg[:GROUP - len(pos)] if len(neg) >= GROUP - len(pos) else None
        if (st // 256) % 5 == 0:
            json.dump(data, open(TFILE + ".tmp", "w", encoding="utf-8"), ensure_ascii=False); os.replace(TFILE + ".tmp", TFILE)
            log(f"오답 뽑기 {min(st + 256, n)}/{n}")
    json.dump(data, open(TFILE + ".tmp", "w", encoding="utf-8"), ensure_ascii=False); os.replace(TFILE + ".tmp", TFILE)
    ok = sum(1 for d in data[:n] if d.get("docs")); RES["train"]["mined"] = ok
    if ok < 800:
        raise RuntimeError(f"오답까지 정해진 글이 {ok}개뿐이다")
    e.close()

class Tuned:
    """가르치는 재순위 모델. 입력 틀·지시문은 지금까지 채점에 쓴 Reranker와 똑같다. LoRA 덧붙임은 float32로 둔다."""
    def __init__(self, adapter=None, trainable=False):
        self.bs, self.ch = 8, GROUP
        if not REAL_RR:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model, PeftModel
        name = TINY or QRR8
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        if TINY:
            try:
                base = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
            except TypeError:
                base = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)
        else:
            base = load_model(AutoModelForCausalLM, name).to(DEV_)
        base.config.use_cache = False
        if trainable:
            base.gradient_checkpointing_enable(); base.enable_input_require_grads()
        if adapter:
            self.pm = PeftModel.from_pretrained(base, adapter, is_trainable=trainable)
        else:
            self.pm = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        for p in self.pm.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        self.core = self.pm.base_model.model
        self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        assert isinstance(self.yes, int) and isinstance(self.no, int) and self.yes != self.no, (self.yes, self.no)
        prefix = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
                  'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.pre, self.suf = self.tok.encode(prefix, add_special_tokens=False), self.tok.encode(suffix, add_special_tokens=False)
        RES["meta"]["tuned_yes_no"] = [int(self.yes), int(self.no)]
        if trainable:
            RES["meta"]["lora_trainable_params"] = int(sum(p.numel() for p in self.pm.parameters() if p.requires_grad))

    def logits2(self, q, idx, maxlen):
        """[문서 수, 2] = (no, yes) 점수. 훈련과 채점이 같은 길을 쓴다."""
        tok = self.tok
        texts = [f"<Instruct>: {TASK_A}\n<Query>: {q}\n<Document>: {DOCS[i][:RERANK_CHARS]}" for i in idx]
        enc = tok(texts, padding=False, truncation="longest_first", return_attention_mask=False, max_length=maxlen - len(self.pre) - len(self.suf))
        enc["input_ids"] = [self.pre + x + self.suf for x in enc["input_ids"]]
        dev = next(self.core.parameters()).device
        batch = tok.pad(enc, padding=True, return_tensors="pt").to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            h = self.core.model(**batch, use_cache=False).last_hidden_state[:, -1, :]
            lg = self.core.lm_head(h).float()
        return torch.stack([lg[:, self.no], lg[:, self.yes]], dim=1)

    def probs(self, q, idx):
        if not REAL_RR:
            return [len(set(q) & set(DOCS[i][:80])) / 20.0 + 0.02 for i in idx]
        with torch.inference_mode():
            return torch.nn.functional.log_softmax(self.logits2(q, idx, 2048), dim=1)[:, 1].exp().cpu().tolist()

    def backward_item(self, d, scale):
        """글 하나(문서 4개)의 손실을 계산해 기울기를 쌓는다. 메모리가 모자라면 문서를 나눠서 한다."""
        labels = [1] * d["npos"] + [0] * (len(d["docs"]) - d["npos"]); tot, st = 0.0, 0
        while st < len(d["docs"]):
            part = d["docs"][st:st + self.ch]
            try:
                lg = self.logits2(d["q"], part, TRAIN_MAXLEN)
                y = torch.tensor(labels[st:st + len(part)], device=lg.device)
                loss = torch.nn.functional.cross_entropy(lg, y, reduction="sum") / len(d["docs"])
                (loss * scale).backward()
            except Exception as exc:
                if not OOM(exc) or self.ch == 1:
                    raise
                lg = loss = None; free_gpu(); self.ch = max(1, self.ch // 2); log(f"메모리 부족, 훈련 묶음을 줄인다: {self.ch}"); continue
            tot += float(loss.detach()); st += len(part)
        return tot

    def run(self, key, jobs, label, deadline=None):
        """jobs: [(set, qid, 질문, [문서 번호])] → RES[key][set][qid][문서 번호] = 점수. 이미 있는 점수는 건너뛴다. 끝까지 했으면 True."""
        total = sum(1 for s, qid, q, idx in jobs for i in dict.fromkeys(idx) if str(i) not in cell(key, s, qid)); done = 0; t = time.time()
        for n, (s, qid, q, idx) in enumerate(jobs, 1):
            if deadline and time.time() > deadline:
                save(); log(f"{label}: 시간이 다 돼서 {n - 1}/{len(jobs)}문항에서 멈춘다"); return False
            sc = cell(key, s, qid)
            todo = sorted([i for i in dict.fromkeys(idx) if str(i) not in sc], key=lambda i: -len(DOCS[i])); st = 0
            while st < len(todo):
                part = todo[st:st + self.bs]
                try:
                    vals = self.probs(q, part)
                except Exception as exc:
                    if not REAL_RR or not OOM(exc) or self.bs == 1:
                        raise
                    free_gpu(); self.bs = max(1, self.bs // 2); log(f"메모리 부족, 재순위 묶음을 줄인다: {self.bs}"); continue
                for i, v in zip(part, vals):
                    sc[str(i)] = round(float(v), 7)
                st += len(part); done += len(part)
            if n % 10 == 0 or n == len(jobs):
                save(); log(f"{label} {n}/{len(jobs)}문항, 문서 {done}/{total}, {done / max(1e-9, time.time() - t):.1f}개/초")
        return True

    def close(self):
        self.__dict__.clear(); free_gpu()

def val_acc(m, val):
    """확인용 글에서 '정답 문서가 묶음 안 1등'인 비율."""
    if REAL_RR:
        m.pm.eval()
    hit = 0
    for d in val:
        p = m.probs(d["q"], d["docs"]); hit += int(max(range(len(p)), key=lambda i: p[i]) < d["npos"])
    return round(hit / max(1, len(val)), 4)

def t3_train():
    data = [d for d in json.load(open(TFILE, encoding="utf-8")) if d.get("docs")]
    val, tr = data[:N_VAL][:N_VAL_USE], data[N_VAL:]
    sp = os.path.join(ADIR, "state.json"); os.makedirs(ADIR, exist_ok=True)
    st = json.load(open(sp)) if os.path.isfile(sp) else {"done": 0, "sec": 0.0, "val_before": None, "loss": []}
    has_adapter = os.path.isfile(os.path.join(ADIR, "adapter_config.json")) and st["done"] > 0
    if not has_adapter:
        st.update({"done": 0, "sec": 0.0, "loss": []})
    m = Tuned(adapter=ADIR if has_adapter else None, trainable=True)
    opt = None
    def keep():
        if REAL_RR:
            m.pm.save_pretrained(ADIR)
            if opt is not None:
                torch.save(opt.state_dict(), os.path.join(ADIR, "opt.pt"))
        else:
            open(os.path.join(ADIR, "adapter_config.json"), "w").write("{}")
        json.dump(st, open(sp + ".tmp", "w")); os.replace(sp + ".tmp", sp)
    if st["val_before"] is None:
        st["val_before"] = val_acc(m, val); log(f"훈련 전 확인: 정답 1등 비율 {st['val_before']}")
    # 다시 채점할 시간(상위 100개에 약 80분)을 남긴다
    budget = min(TRAIN_SEC, MAX_SEC - (time.time() - T0) - 4800)
    if budget < min(600, TRAIN_SEC * 0.5) and st["done"] == 0:
        raise RuntimeError(f"훈련할 시간이 {budget:.0f}초뿐이다")
    log(f"훈련 시작: 교재 {len(tr)}개 중 {st['done']}개까지 봤다. 이번에 쓸 수 있는 시간 {budget - st['sec']:.0f}초")
    if REAL_RR:
        params = [p for p in m.pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        if has_adapter and os.path.isfile(os.path.join(ADIR, "opt.pt")):
            try:
                opt.load_state_dict(torch.load(os.path.join(ADIR, "opt.pt"), map_location=params[0].device))
            except Exception as exc:
                log(f"옵티마이저 상태를 못 읽어 새로 시작한다: {exc}")
        m.pm.train()
    skipped = 0
    t0 = time.time(); i = st["done"]; step = i // GROUP; run_loss = []
    while i < len(tr) and st["sec"] + (time.time() - t0) < budget:
        group = tr[i:i + GROUP]
        if REAL_RR:
            for g in opt.param_groups:
                g["lr"] = LR * min(1.0, (step + 1) / WARM)
            ls = sum(m.backward_item(d, 1.0 / len(group)) for d in group) / len(group)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if ls != ls or ls in (float("inf"), float("-inf")) or not bool(torch.isfinite(gn)):
                opt.zero_grad(set_to_none=True); skipped += 1; i += len(group); step += 1
                log(f"걸음 {step}: 손실이나 기울기가 숫자가 아니라 건너뛴다(지금까지 {skipped}번)")
                if skipped > 20:
                    raise RuntimeError("숫자가 아닌 손실이 20번 넘게 나왔다")
                continue
            opt.step(); opt.zero_grad(set_to_none=True)
        else:
            ls = 0.7 / (1 + step / 50)
        run_loss.append(ls); i += len(group); step += 1
        if step % 25 == 0:
            el = st["sec"] + time.time() - t0
            log(f"훈련 {i}/{len(tr)}글, 걸음 {step}, 손실 {sum(run_loss[-25:]) / len(run_loss[-25:]):.4f}, {i * GROUP / max(1, el):.2f}문서/초")
        if step % 250 == 0:
            st["sec"] += time.time() - t0; t0 = time.time(); st["done"] = i
            st["loss"].append(round(sum(run_loss[-250:]) / len(run_loss[-250:]), 4)); keep()
        if FAKE and not TINY and step >= 120:
            break
    st["sec"] += time.time() - t0; st["done"] = i
    if run_loss:
        st["loss"].append(round(sum(run_loss[-250:]) / len(run_loss[-250:]), 4))
    keep()
    st["val_after"] = val_acc(m, val); keep()
    RES["train"].update({"queries_seen": st["done"], "train_pool": len(tr), "train_seconds": round(st["sec"]), "loss_by_250_steps": st["loss"],
                         "val_top1_before": st["val_before"], "val_top1_after": st["val_after"],
                         "kinds_seen": dict(collections.Counter(d["kind"] for d in tr[:st["done"]])),
                         "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": "q,k,v,o", "lr": LR, "warmup": WARM, "group": GROUP, "maxlen": TRAIN_MAXLEN}})
    log(f"훈련 끝: 글 {st['done']}개, {st['sec']:.0f}초, 확인 {st['val_before']} → {st['val_after']}")
    m.close()
    RES["train"]["skipped_steps"] = skipped if REAL_RR else 0
    if st["done"] < 400:
        RES["train"]["too_few"] = True; log(f"주의: 훈련이 글 {st['done']}개에서 끝났다(너무 적다). 그래도 다시 채점은 한다")

def t4_rr_top100():
    m = Tuned(adapter=ADIR if REAL_RR else None)
    if REAL_RR:
        m.pm.eval()
    m.run("rr8T", [("klay", qid, q, K3SRC[qid]["q"][:100]) for qid, q in SETS["klay"]], "가르친 재순위(상위 100)")
    m.close()

def t5_rr_rest():
    m = Tuned(adapter=ADIR if REAL_RR else None)
    if REAL_RR:
        m.pm.eval()
    full = m.run("rr8T", [("klay", qid, q, union3(qid)) for qid, q in SETS["klay"]], "가르친 재순위(나머지 길)", deadline=T0 + MAX_SEC + 900)
    m.close()
    if not full:
        raise RuntimeError("시간 상한으로 일부 문항만 했다(다시 실행하면 이어서 한다)")

KHUM = os.path.join(OUT_DIR, "khum.json")
def t6_khum_embed():
    if not os.path.isfile(KHUM):
        raise RuntimeError("사람 질문 파일(khum.json)이 아직 없다")
    H = json.load(open(KHUM, encoding="utf-8")); e = Emb8()
    e.search([("khum", hid, "q", t) for hid, t in sorted(H.items())], TASK_A, 100); e.close()
    RES["meta"]["n_khum"] = len(H)

def t7_khum_rr():
    H = json.load(open(KHUM, encoding="utf-8")); jobs = [("khum", hid, t, cell("src", "khum", hid)["q"][:100]) for hid, t in sorted(H.items())]
    m = Tuned(adapter=ADIR if REAL_RR else None)
    if REAL_RR:
        m.pm.eval()
        with m.pm.disable_adapter():
            m.run("rr8", jobs, "기본 재순위(사람 질문)")
    else:
        m.run("rr8", jobs, "기본 재순위(사람 질문)")
    m.run("rr8T", jobs, "가르친 재순위(사람 질문)")
    m.close()

stage("T1_build_train", t1_build_train)
stage("T2_mine", t2_mine)
stage("T3_train", t3_train)
stage("T4_rr_top100", t4_rr_top100)
stage("T5_rr_rest", t5_rr_rest)
if os.path.isfile(KHUM):
    stage("T6_khum_embed", t6_khum_embed)
    stage("T7_khum_rr", t7_khum_rr)
else:
    RES["status"]["T6_khum_embed"] = "skip 사람 질문 파일 없음"; log("사람 질문 파일(khum.json)이 없어 그 단계는 건너뛴다")
RES["meta"]["seconds_total"] = round(sum(RES["secs"].values()), 1)
save()
log("단계: " + json.dumps(RES["status"], ensure_ascii=False))
log(f"끝: {OUT_JSON} ({os.path.getsize(OUT_JSON) / 1e6:.1f}MB)")
