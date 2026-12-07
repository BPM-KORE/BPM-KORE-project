"""kore_k1_job.py(11/20에 돌린 것) → kore_k1b_job.py(보충 실행). 실험 내용(모델·지시문·구성)은 그대로, 고치는 것은 세 가지:
 1) 재순위 메모리: 마지막 위치의 출력만 계산(값은 같다) + 메모리 부족이면 묶음을 줄여 다시
 2) 11/20 이어 하기가 남긴 구멍 메우기: 원 질문이 대신 들어간 재작성 임베딩 순위를 지우고, 잘못 '끝남'이 된 단계를 다시 연다
 3) jinja2 설치"""
import re
s = open("scripts/kore_k1_job.py", encoding="utf-8").read()
def sub(old, new, count=1):
    global s
    assert s.count(old) >= 1, old[:60]
    s = s.replace(old, new) if count == 0 else s.replace(old, new, count)
sub('"scikit-learn", "scipy", "sentencepiece"], check=False)', '"scikit-learn", "scipy", "sentencepiece", "jinja2>=3.1"], check=False)')
# 2) 구멍 메우기(한 번만)
sub('RES["meta"]["sets_sig"] = _sig\n', '''RES["meta"]["sets_sig"] = _sig
if RES["status"] and not RES["meta"].get("repair_1b"):
    _n = 0
    for _s in RES["rank"]:
        for _q, _r in RES["rank"][_s].items():
            for _k in ("rwg:qemb", "rwg:qemb06"):
                if _k in _r:
                    del _r[_k]; _n += 1
    for _st in ("D_qwen_embed4b", "E_bge_rerank", "F_qwen_rerank4b", "G_llm_judge", "I_lite06"):
        RES["status"].pop(_st, None)
    RES["meta"]["repair_1b"] = f"재작성 임베딩 순위 {_n}개를 지우고 D·E·F·G·I 단계를 다시 열었다"
    log("보충 실행: " + RES["meta"]["repair_1b"])
''')
# 1) 재순위 메모리
old_score = '''            batch = tok.pad(enc, padding=True, return_tensors="pt").to(DEV_)
            with torch.inference_mode():
                lg = model(**batch).logits[:, -1, :].float()
            two = torch.stack([lg[:, no_id], lg[:, yes_id]], dim=1)
            return torch.nn.functional.log_softmax(two, dim=1)[:, 1].exp().cpu().tolist()'''
new_score = '''            batch = tok.pad(enc, padding=True, return_tensors="pt").to(DEV_)
            with torch.inference_mode():
                if hasattr(model, "model") and hasattr(model, "lm_head"):
                    h = model.model(**batch, use_cache=False).last_hidden_state[:, -1, :]   # 마지막 위치만(값은 logits[:, -1]과 같다)
                    lg = model.lm_head(h).float()
                else:
                    lg = model(**batch, use_cache=False).logits[:, -1, :].float()
            two = torch.stack([lg[:, no_id], lg[:, yes_id]], dim=1)
            return torch.nn.functional.log_softmax(two, dim=1)[:, 1].exp().cpu().tolist()'''
sub(old_score, new_score)
old_loop = '''            for st in range(0, len(todo), bs):
                part = todo[st:st + bs]
                for i, v in zip(part, score(q, part)):
                    sc[str(i)] = round(float(v), 5)
            if n % 25 == 0:
                log(f"{key} {s} {n}/{len(SETS[s])}"); save()'''
new_loop = '''            st = 0
            while st < len(todo):
                part = todo[st:st + bs]
                try:
                    vals = score(q, part)
                except Exception as exc:
                    if FAKE or "out of memory" not in str(exc).lower() or bs == 1:
                        raise
                    free_gpu(); bs = max(1, bs // 2); log(f"메모리 부족, 재순위 묶음을 줄인다: {bs}")
                    continue
                for i, v in zip(part, vals):
                    sc[str(i)] = round(float(v), 7)
                st += len(part)
            if n % 25 == 0:
                log(f"{key} {s} {n}/{len(SETS[s])}"); save()'''
sub(old_loop, new_loop)
sub('    bs = 8 if "8B" in name else 16\n    for s in SETS:', '    bs = 4 if "8B" in name else 8\n    for s in SETS:')

# 앞 단계가 안 끝났으면 뒤 단계를 '끝남'으로 남기지 않는다(11/20의 구멍이 다시 나지 않게)
sub('def by(score, cands):', '''def _need(*names):
    bad = [n for n in names if not RES["status"].get(n, "").startswith("ok")]
    if bad:
        raise RuntimeError("앞 단계가 안 끝났다: " + ", ".join(bad))

def by(score, cands):''')
for fn, deps in (("stage_e", '"C_rewrite", "D_qwen_embed4b"'), ("stage_f", '"C_rewrite", "D_qwen_embed4b"'), ("stage_g", '"C_rewrite", "D_qwen_embed4b"'), ("stage_i", '"C_rewrite"')):
    sub(f"def {fn}():\n", f"def {fn}():\n    _need({deps})\n")
# LLM 채점도 마지막 위치만 계산(값은 같다)
sub("""            with torch.inference_mode():
                lg = model(**enc).logits[:, -1, :].float()
            vals = (lg[:, GEN["yes"]] - lg[:, GEN["no"]]).cpu().tolist()""", """            with torch.inference_mode():
                try:
                    lg = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
                except TypeError:
                    lg = model(**enc).logits[:, -1, :].float()
            vals = (lg[:, GEN["yes"]] - lg[:, GEN["no"]]).cpu().tolist()""")
compile(s, "kore_k1b_job.py", "exec")
open("brev2/remote/kore_k1b_job.py", "w", encoding="utf-8").write(s)
print("ok", len(s))
