"""kore_k3_job.py의 앞부분(말뭉치·임베딩·재순위 틀)에 k7_tail.py를 붙여 kore_k7_job.py를 만든다."""
import ast
import os
W = os.environ.get('KORE_PKG', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src = open(f'{W}/brev2/remote/kore_k3_job.py', encoding='utf-8').read().split('\n')
head = '\n'.join(src[:366]); tail = open(f'{W}/scripts/k7_tail.py', encoding='utf-8').read()
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:60], s.count(a)); return s.replace(a, b)
new_top = ("# KORE v7 — 재순위 모델(Qwen3-Reranker-8B)을 '조문만 보고 만든 글'로 가르치고(LoRA), 단계 3에서 모아 둔 후보를 다시 채점한다.\n"
           "# 규칙: KORE_v7_사전지정_2026-11-21.md. 단계 3 디스크(~/kore_v5_step1)의 문서 임베딩과 result_k3.json을 다시 쓴다.\n"
           "# 교재: ~/kore_v5_step1/v7_train.zip(Kaggle에서 만든 긴 글), v6_index.zip(있으면), result_k3.json의 짧은 질문.\n"
           "# 결과: ~/kore_v5_step1/result_k7.json, 덧붙임 가중치 ~/kore_v5_step1/adapter_k7/. 정답은 이 파일에 없다. 끊기면 다시 실행하면 이어서 한다.")
head = '\n'.join([new_top] + head.split('\n')[5:])
head = rep(head, 'import os, sys, json, time, re, gc, hashlib, subprocess, shutil, collections', 'import os, sys, json, time, re, gc, hashlib, subprocess, shutil, collections, random, glob, zipfile')
head = rep(head, 'MAX_SEC = float(os.environ.get("KORE_K3_MAX_SEC", 4.8 * 3600))', 'MAX_SEC = float(os.environ.get("KORE_K7_MAX_SEC", 4.6 * 3600))')
head = rep(head, '"sentencepiece", "jinja2>=3.1"]', '"sentencepiece", "jinja2>=3.1", "peft>=0.13"]')
head = rep(head, 'OUT_JSON = os.path.join(OUT_DIR, "result_k3.json")', 'OUT_JSON = os.path.join(OUT_DIR, "result_k7.json")')
head = rep(head, 'KEYS = ("meta", "status", "src", "sim", "gen", "rr8", "rr8B", "idx", "secs")', 'KEYS = ("meta", "status", "src", "sim", "rr8", "rr8T", "train", "secs")')
a = head.index('NEEDS = {'); b = head.index('def stage(name, fn):')
head = head[:a] + ('NEEDS = {"T2_mine": ("T1_build_train",), "T3_train": ("T2_mine",), "T4_rr_top100": ("T3_train",),\n'
                   '         "T5_rr_rest": ("T4_rr_top100",), "T7_khum_rr": ("T3_train", "T6_khum_embed")}\n\n') + head[b:]
out = head + '\n' + tail; ast.parse(out)
open(os.environ.get('KORE_K7_OUT', f'{W}/brev2/remote/kore_k7_job.py'), 'w', encoding='utf-8').write(out); print('built', len(out.split('\n')), 'lines')
