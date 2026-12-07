# Extracted verbatim from the single code cell of notebooks/v2_experiment.ipynb (Colab/Kaggle notebook).
# ============================================================================
# KORE v2 실험 셀 (2026-11-16) — Colab 단일 셀. T4 런타임에서 "모두 실행".
#
# 무엇을 재나: 일반인이 일상어로 쓴 질문(14개)과, 같은 내용을 전문 용어로 쓴 질문(14개)의 검색·답변 차이.
#             그리고 KORE v2가 일반인 질문에서 그 차이를 얼마나 줄이는가.
# 비교: 기본 RAG(BM25 상위 3) / 센 RAG(dense bge-m3 상위 3) / KORE v2(말뭉치 근거 재작성 + RRF + LLM 선택)
# 이 셀은 정답 조문을 모른다(새 14문항). 순위·재작성·점수·답만 남기고, 채점은 밖에서 한다.
# dev 20문항은 설정 재현 확인용으로 같이 돈다(BM25 R@3 0.483·R@10 0.596, dense R@3 0.688·R@10 0.917이 나와야 한다).
# Drive 마운트 없음. 비밀키 없음. 유료 API 없음. 결과는 맨 아래 JSON 한 덩어리로 출력한다.
# 예상 시간: T4에서 30분 안팎.
# ============================================================================
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback

T0 = time.time()


def log(*a) -> None:
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


FAKE = os.environ.get("KORE_FAKE") == "1"          # 로컬 흐름 시험용(모델 없이)
REPO_URL = "https://github.com/BPM-KORE/BPM-KORE-project.git"
REPO = os.environ.get("KORE_REPO_DIR", "/content/BPM-KORE-project")
COMMIT = "50d349e"                                  # 지금까지 실험한 커밋(말뭉치 776행이 들어 있다)
OUT_JSON = os.environ.get("KORE_OUT", "/content/kore_v2_result.json")
DENSE_MODEL = "BAAI/bge-m3"
DEPTH, POOL, RRF_K = 30, 20, 60
NEW_CAP, REWRITE_CAP = 256, 160
GROUND_DOCS, GROUND_CHARS, RERANK_CHARS = 8, 220, 1500

LAY = [
    ("A01", "개인정보 유출 피해가 미미하다면 과징금으로 끝날 수 있을까?"),
    ("A02", "자신의 개인정보가 유출되었다는 알림은 어떤 과정을 거쳐서 진행될까?"),
    ("A03", "닉네임도 개인정보일까?"),
    ("A04", "CCTV에 저장된 걸 개인정보로 볼 수 있을까?"),
    ("A05", "공익적 성격을 띄는 정보인데 공개되면 개인에게 피해가 가는 정보는 공개되지 않을 수 있을까?"),
    ("A06", "통신 설비를 시공하거나 다루는 기술자가 되기 위한 자격 요건은?"),
    ("A07", "통신 설비 설치 중에 통신을 이용하는 다른 서비스에 지장이 생기면 손해배상 절차는?"),
    ("A08", "공공기관 서비스에서 개인정보 유출이 일어날 경우에 대한 대처방안으로 법률로 정한게 있나요"),
    ("A09", "전자정부에서 시스템문제에 대응하는 정해진 절차에는 무엇이있나요"),
    ("A10", "공공기관간 국민의 개인정보를 공유하는 경유가있나요?"),
    ("A11", "공공기관의 데이터의 저작권은 어떻게 되나요"),
    ("A12", "공공데이터를 요청할때 정해진 문서양식이 있나요"),
    ("A13", "공기업임원의 인사에 관해서 정해진 규정들이 있을까요"),
    ("A14", "공기업의 채용지리 발생시에 대한 대응방안이 정해져있나요"),
]
EXP = [
    ("A01", "개인정보 보호법상 개인정보가 유출되었으나 정보주체의 피해가 경미한 경우, 과징금 부과·면제 기준과 과징금 외에 적용될 수 있는 제재는 무엇인가?"),
    ("A02", "개인정보 보호법 및 시행령상 개인정보 유출 시 개인정보처리자가 정보주체에게 하는 유출 통지의 시기·방법·통지 사항과 보호위원회 신고 절차는 무엇인가?"),
    ("A03", "개인정보 보호법의 개인정보 정의상, 닉네임처럼 그 자체로는 특정 개인을 알아볼 수 없더라도 다른 정보와 쉽게 결합하여 알아볼 수 있는 정보는 개인정보에 해당하는가?"),
    ("A04", "개인정보 보호법상 고정형 영상정보처리기기(폐쇄회로 텔레비전)로 촬영·저장된 영상은 개인을 알아볼 수 있는 경우 개인정보에 해당하는가?"),
    ("A05", "공공기관의 정보공개에 관한 법률상 비공개 대상 정보 중 공개될 경우 사생활의 비밀 또는 자유를 침해할 우려가 있는 개인에 관한 정보는, 공익을 위하여 필요한 경우와 어떻게 구별하여 비공개할 수 있는가?"),
    ("A06", "정보통신공사업법상 정보통신기술자의 정의와 자격 인정 요건·절차는 무엇인가?"),
    ("A07", "정보통신공사업법상 공사업자가 시공관리 부실로 타인에게 손해를 입힌 경우의 손해배상책임과 손해배상 보험·공제 가입 의무는 어떻게 규정되어 있는가?"),
    ("A08", "공공기관이 개인정보처리자인 경우, 개인정보 보호법 및 시행령상 개인정보 유출 시 취해야 하는 정보주체 통지, 보호위원회 신고, 피해 최소화 조치는 무엇인가?"),
    ("A09", "전자정부법 및 시행령상 행정기관등의 정보시스템 장애 예방·대응·복구와 장애상황 통보 및 사후관리 절차는 어떻게 규정되어 있는가?"),
    ("A10", "공공기관 간 개인정보 공유의 법적 근거로서, 전자정부법상 행정정보 공동이용과 개인정보 보호법상 개인정보의 목적 외 이용·제3자 제공 요건은 무엇인가?"),
    ("A11", "공공데이터의 제공 및 이용 활성화에 관한 법률상 저작권법 등에 따른 제3자의 권리가 포함된 공공데이터는 제공대상에서 어떻게 취급되며, 이를 이용한 자의 책임은 어떻게 되는가?"),
    ("A12", "공공데이터의 제공 및 이용 활성화에 관한 법률 및 시행령상 공표된 제공대상 외의 공공데이터에 대한 제공신청은 어떤 신청서와 절차로 하는가?"),
    ("A13", "공공기관의 운영에 관한 법률상 공기업 임원의 임면 절차, 임기, 임원추천위원회, 결격사유는 어떻게 규정되어 있는가?"),
    ("A14", "공공기관의 운영에 관한 법률상 채용비위가 발생한 경우 수사·감사 의뢰, 채용비위 행위자 명단 공개, 관련자 합격취소 등의 조치는 어떻게 규정되어 있는가?"),
]

# 프롬프트는 한 가지로 고정한다. 결과를 보고 고치지 않는다.
BLIND_PROMPT = (  # 11/10 G2 진단 S3와 같은 문장(맹목 재작성: 말뭉치를 보지 않는다)
    "다음은 일반인이 쓴 질문이다. 이 질문의 답이 대한민국 법령 조문에 있다면 그 조문이 어떤 문장으로 "
    "쓰여 있을지, 법령 문체와 법령 용어로 조문 2~3문장을 지어서 써라. 법 이름과 조 번호는 쓰지 말고 "
    "조문 내용만 써라.\n\n질문: {q}\n조문:"
)
GROUND_PROMPT = (  # 말뭉치 근거 재작성: 1차 검색 결과에서 전문 용어를 배운다(분야에 묶이지 않는 문장)
    "아래는 일반인이 쓴 질문과, 그 질문으로 전문 문서 모음을 검색해 나온 문서 발췌 {n}개다. "
    "발췌 중에는 질문과 관계없는 것도 섞여 있다.\n"
    "질문에 답하는 데 관련 있는 발췌에서 쓰는 전문 용어를 골라, 같은 내용을 그 분야 전문가가 물을 법한 "
    "질문 한두 문장으로 다시 써라. 관계없는 발췌의 용어는 쓰지 마라. 다시 쓴 질문만 출력하라.\n\n"
    "질문: {q}\n\n발췌:\n{docs}\n\n전문가 질문:"
)
RERANK_PROMPT = (
    "질문: {q}\n\n문서 제목: {title}\n문서 내용: {text}\n\n"
    "이 문서에 위 질문에 답하는 데 직접 필요한 내용이 들어 있는가? '예' 또는 '아니오'로만 답하라."
)

RES: dict = {"meta": {"commit": COMMIT, "dense_model": DENSE_MODEL, "depth": DEPTH, "pool": POOL, "rrf_k": RRF_K,
                      "new_cap": NEW_CAP, "fake": FAKE}, "status": {}, "rank": {}, "rewrite": {}, "rel": {}, "gen": {}}


def save() -> None:
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(RES, fh, ensure_ascii=False)


def stage(name: str, fn) -> bool:
    t = time.time()
    try:
        fn()
        RES["status"][name] = f"ok {time.time() - t:.0f}s"
        ok = True
    except Exception as exc:  # 한 단계가 죽어도 지금까지 결과는 남긴다
        RES["status"][name] = f"FAIL {type(exc).__name__}: {str(exc)[:300]}"
        RES.setdefault("trace", {})[name] = traceback.format_exc()[-2500:]
        print(traceback.format_exc(), flush=True)
        ok = False
    log(name, RES["status"][name])
    save()
    return ok


# ----------------------------- 준비 -----------------------------
if not os.path.isdir(os.path.join(REPO, ".git")):
    r = subprocess.run(["git", "clone", "-q", REPO_URL, REPO], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("git clone 실패: " + r.stderr[-300:])
r = subprocess.run(["git", "checkout", "-q", COMMIT], cwd=REPO, capture_output=True, text=True)
if r.returncode != 0:
    sys.exit("git checkout 실패: " + r.stderr[-300:])
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from kore.generation import ExtractiveGenerator, GeneratorSpec  # noqa: E402
from kore.io import load_knowledge, load_questions  # noqa: E402
from kore.pipeline import load_config  # noqa: E402
from kore.retrieval import BM25Retriever  # noqa: E402

ITEMS = load_knowledge(os.path.join(REPO, "team/provisional/law/knowledge.csv"))
DEV = [q for q in load_questions(os.path.join(REPO, "experiments/eval_normalization/evaluation_questions_20_v2.csv"), ITEMS)
       if q.split != "test"]
CFG, _ = load_config(os.path.join(REPO, "configs/default.json"))
SPEC = GeneratorSpec.from_json(os.path.join(REPO, "configs/generator.json"))
ID2I = {it.id: i for i, it in enumerate(ITEMS)}
BM25 = BM25Retriever(ITEMS, k1=CFG.bm25_k1, b=CFG.bm25_b, tokenizer_mode=CFG.tokenizer_mode)
SETS = {"dev": [(q.question_id, q.question) for q in DEV], "lay": LAY, "exp": EXP}
QTEXT = {s: dict(v) for s, v in SETS.items()}
RES["meta"]["n_items"] = len(ITEMS)
RES["meta"]["first_ids"] = [it.id for it in ITEMS[:3]]
RES["meta"]["last_id"] = ITEMS[-1].id

HAS_GPU = False
if not FAKE:
    import torch  # noqa: E402
    HAS_GPU = bool(torch.cuda.is_available())
    RES["meta"]["gpu"] = torch.cuda.get_device_name(0) if HAS_GPU else "none"
log(f"문서 {len(ITEMS)}개, dev {len(DEV)}문항, 일반인 {len(LAY)}, 전문가 {len(EXP)}, GPU: {RES['meta'].get('gpu', 'fake')}")


class _FakeEncoder:
    name = "fake-encoder"

    def encode(self, texts, kind):
        out = []
        for t in texts:
            v = [0.0] * 64
            for i in range(len(t) - 1):
                v[(ord(t[i]) * 31 + ord(t[i + 1])) % 64] += 1.0
            n = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / n for x in v])
        return out


ENC = None
D = None


def bm25_rank(text: str) -> list[int]:
    return [ID2I[c.id] for c in BM25.retrieve(text, k=DEPTH)]


def dense_rank(text: str) -> list[int]:
    q = np.asarray(ENC.encode([text], "query")[0], dtype=np.float32)
    s = D @ q
    order = np.lexsort((np.arange(len(s)), -s))[:DEPTH]
    return [int(i) for i in order]


def put_rank(s: str, qid: str, variant: str, text: str) -> None:
    slot = RES["rank"].setdefault(s, {}).setdefault(qid, {})
    slot[f"{variant}:bm25"] = bm25_rank(text)
    slot[f"{variant}:dense"] = dense_rank(text)


def rrf(lists: list[list[int]], k: int = RRF_K) -> list[int]:
    sc: dict[int, float] = {}
    for lst in lists:
        for r, d in enumerate(lst, start=1):
            sc[d] = sc.get(d, 0.0) + 1.0 / (k + r)
    return sorted(sc, key=lambda d: (-sc[d], d))


def recall_at(ranked: list[int], gold: list[int], k: int) -> float:
    return sum(1 for g in gold if g in ranked[:k]) / len(gold)


def dev_table(label: str, fn) -> None:
    r3 = sum(recall_at(fn(q.question_id), [ID2I[g] for g in q.expected_source_ids], 3) for q in DEV) / len(DEV)
    r10 = sum(recall_at(fn(q.question_id), [ID2I[g] for g in q.expected_source_ids], 10) for q in DEV) / len(DEV)
    RES.setdefault("dev_check", {})[label] = [round(r3, 4), round(r10, 4)]
    log(f"  dev {label:<34} R@3 {r3:.3f}  R@10 {r10:.3f}")


# ----------------------------- A: 기본 순위 -----------------------------
def stage_a() -> None:
    global ENC, D
    if FAKE:
        ENC = _FakeEncoder()
    else:
        from kore.dense import HFEncoder
        ENC = HFEncoder(DENSE_MODEL)
    vecs = ENC.encode([f"{i.title}. {i.text}" for i in ITEMS], "passage")
    D = np.asarray(vecs, dtype=np.float32)
    D /= np.clip(np.linalg.norm(D, axis=1, keepdims=True), 1e-9, None)
    log("문서 임베딩 완료", D.shape)
    for s, qs in SETS.items():
        for qid, text in qs:
            put_rank(s, qid, "q", text)
    R = RES["rank"]["dev"]
    dev_table("BM25(질문)  [기대 0.483/0.596]", lambda q: R[q]["q:bm25"])
    dev_table("dense(질문) [기대 0.688/0.917]", lambda q: R[q]["q:dense"])
    dev_table("RRF(dense+BM25)", lambda q: rrf([R[q]["q:dense"], R[q]["q:bm25"]]))


# ----------------------------- B: 생성 모델 -----------------------------
GEN = None
YES_ID = NO_ID = None


def stage_b() -> None:
    global GEN, YES_ID, NO_ID
    if FAKE:
        GEN = ExtractiveGenerator()
        return
    if not HAS_GPU:
        raise RuntimeError("GPU 없음: 런타임 유형을 T4로 바꾸고 다시 실행한다")
    from kore.generation import HFGenerator
    GEN = HFGenerator(GeneratorSpec.from_dict({**SPEC.to_dict(), "max_new_tokens": NEW_CAP}))
    tok = GEN._tok
    YES_ID = tok.encode("예", add_special_tokens=False)[0]
    NO_ID = tok.encode("아니오", add_special_tokens=False)[0]
    RES["meta"]["yes_no_tokens"] = [tok.decode([YES_ID]), tok.decode([NO_ID]), int(YES_ID), int(NO_ID)]
    RES["meta"]["generator"] = GEN.name
    log("생성 모델 로딩 완료", GEN.name, RES["meta"]["yes_no_tokens"])


def chat_prompt(user_text: str) -> str:
    tok = GEN._tok
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                       add_generation_prompt=True, **(GEN.spec.chat_template_kwargs or {}))
    return user_text


def raw_generate(user_text: str, cap: int) -> str:
    if FAKE:
        return user_text.split("질문: ")[-1].split("\n")[0] + " 개인정보처리자 정보주체 통지"
    tok, torch_ = GEN._tok, GEN._torch
    enc = tok(chat_prompt(user_text), return_tensors="pt", add_special_tokens=False).to(GEN._device)
    n_in = int(enc["input_ids"].shape[1])
    with torch_.inference_mode():
        out = GEN._model.generate(**enc, max_new_tokens=cap, do_sample=False, pad_token_id=GEN._pad_id())
    return tok.decode(out[0][n_in:], skip_special_tokens=True).strip()


def rel_score(question: str, item) -> float:
    """예/아니오 첫 토큰 로짓 차이. 클수록 '이 문서가 질문에 답하는 데 필요하다'."""
    if FAKE:
        return float(len(set(question) & set(item.text[:300])))
    tok, torch_ = GEN._tok, GEN._torch
    user = RERANK_PROMPT.format(q=question, title=item.title, text=item.text[:RERANK_CHARS])
    enc = tok(chat_prompt(user), return_tensors="pt", add_special_tokens=False).to(GEN._device)
    with torch_.inference_mode():
        logits = GEN._model(**enc).logits[0, -1].float()
    return float(logits[YES_ID] - logits[NO_ID])


# ----------------------------- C: 재작성 -----------------------------
def stage_c() -> None:
    for s in ("dev", "lay"):
        for qid, q in SETS[s]:
            slot = RES["rewrite"].setdefault(s, {}).setdefault(qid, {})
            if "blind" not in slot:
                slot["blind"] = raw_generate(BLIND_PROMPT.format(q=q), REWRITE_CAP)
            if "ground" not in slot:
                top = RES["rank"][s][qid]["q:dense"][:GROUND_DOCS]
                docs = "\n".join(f"[{n}] {ITEMS[i].title}: {ITEMS[i].text[:GROUND_CHARS]}" for n, i in enumerate(top, 1))
                slot["ground"] = raw_generate(GROUND_PROMPT.format(n=len(top), q=q, docs=docs), REWRITE_CAP)
            put_rank(s, qid, "rwb", slot["blind"] or q)
            put_rank(s, qid, "rwg", slot["ground"] or q)
        log(f"재작성 완료: {s}")
        save()
    R = RES["rank"]["dev"]
    dev_table("후보: RRF(dense q + 맹목재작성 2)", lambda q: cand_blind("dev", q))
    dev_table("후보: RRF(dense q + 근거재작성 2)", lambda q: cand_ground("dev", q))


def cand_ground(s: str, qid: str) -> list[int]:
    r = RES["rank"][s][qid]
    return rrf([r["q:dense"], r["rwg:dense"], r["rwg:bm25"]])


def cand_blind(s: str, qid: str) -> list[int]:
    r = RES["rank"][s][qid]
    return rrf([r["q:dense"], r["rwb:dense"], r["rwb:bm25"]])


# ----------------------------- D: LLM 선택 점수 -----------------------------
def stage_d() -> None:
    for s in ("dev", "lay"):
        for qid, q in SETS[s]:
            slot = RES["rel"].setdefault(s, {}).setdefault(qid, {})
            cands = list(dict.fromkeys(RES["rank"][s][qid]["q:dense"][:POOL] + cand_ground(s, qid)[:POOL]))
            for i in cands:
                if str(i) not in slot:
                    slot[str(i)] = round(rel_score(q, ITEMS[i]), 4)
        log(f"선택 점수 완료: {s}")
        save()
    dev_table("센 RAG + LLM 선택", lambda q: select("dev", q, RES["rank"]["dev"][q]["q:dense"][:POOL]))
    dev_table("KORE v2 (근거재작성 후보 + LLM 선택)", lambda q: select("dev", q, cand_ground("dev", q)[:POOL]))


def select(s: str, qid: str, cands: list[int]) -> list[int]:
    rel = RES["rel"][s][qid]
    pos = {d: n for n, d in enumerate(cands)}
    return sorted(cands, key=lambda d: (-rel[str(d)], pos[d]))


# ----------------------------- E: 답 생성 -----------------------------
def stage_e() -> None:
    cache: dict[tuple, str] = {}

    def answer(question: str, ids: list[int]) -> str:
        key = (question, tuple(ids))
        if key not in cache:
            try:
                cache[key] = GEN.generate(question, [ITEMS[i] for i in ids])
            except Exception as exc:  # 프롬프트 초과 등
                cache[key] = f"[생성 실패] {type(exc).__name__}: {str(exc)[:120]}"
        return cache[key]

    plan = []
    for qid, q in SETS["lay"]:
        r = RES["rank"]["lay"][qid]
        plan += [("lay", qid, "none", q, []), ("lay", qid, "basic", q, r["q:bm25"][:3]),
                 ("lay", qid, "strong", q, r["q:dense"][:3]),
                 ("lay", qid, "kore_v2", q, select("lay", qid, cand_ground("lay", qid)[:POOL])[:3])]
    for qid, q in SETS["exp"]:
        r = RES["rank"]["exp"][qid]
        plan += [("exp", qid, "basic", q, r["q:bm25"][:3]), ("exp", qid, "strong", q, r["q:dense"][:3])]
    for n, (s, qid, name, q, ids) in enumerate(plan, 1):
        slot = RES["gen"].setdefault(s, {}).setdefault(qid, {})
        if name not in slot:
            slot[name] = {"ids": ids, "answer": answer(q, ids)}
        if n % 14 == 0:
            log(f"답 생성 {n}/{len(plan)}")
            save()


ok = stage("A_base_ranks", stage_a)
ok = ok and stage("B_load_llm", stage_b)
ok = ok and stage("C_rewrite", stage_c)
ok = ok and stage("D_select_scores", stage_d)
ok = ok and stage("E_generate", stage_e)
RES["meta"]["seconds"] = round(time.time() - T0)
save()
print("단계:", json.dumps(RES["status"], ensure_ascii=False))
print("dev 확인:", json.dumps(RES.get("dev_check", {}), ensure_ascii=False))
print("<<<KORE_V2_JSON_BEGIN>>>")
print(json.dumps(RES, ensure_ascii=False, separators=(",", ":")))
print("<<<KORE_V2_JSON_END>>>")

