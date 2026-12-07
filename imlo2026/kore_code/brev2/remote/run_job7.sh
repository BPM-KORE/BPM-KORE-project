#!/usr/bin/env bash
# GPU 인스턴스 안에서 도는 실행기(v7: 재순위 모델 가르치기 + 다시 채점). kore_brev7.sh launch가 백그라운드로 띄운다.
# 끝나면 ~/kore_v5_step1/DONE 에 종료 코드를 적는다. 로그: ~/kore_v5_step1/run7.log
# 네 컴퓨터가 잠들어도 돈이 새지 않게, 끝난 뒤(또는 시간 상한에) 인스턴스가 스스로 꺼진다.
set -u
OUT=~/kore_v5_step1
mkdir -p "$OUT"
LOG="$OUT/run7.log"
exec 9>"$OUT/run7.lock"
if ! flock -w 45 9; then
  echo "== $(date -Is) 다른 run_job7.sh(또는 그 job)가 아직 돈다. 이번 실행은 그만둔다" >> "$LOG"; exit 1
fi
HARD_SEC="${KORE_HARD_SEC:-18900}"        # 이 시간이 지나면 무조건 끈다
WAIT_FETCH_SEC="${KORE_WAIT_FETCH_SEC:-1500}"   # 끝난 뒤 결과를 받아 갈 때까지 기다리는 시간(25분)
AUTO_OFF="${KORE_AUTO_OFF:-1}"
START=$(date +%s)
rm -f "$OUT/DONE" "$OUT/FETCHED" "$OUT/TIMEOUT"
power_off() { [ "$AUTO_OFF" = "1" ] && (sudo -n shutdown -h now || sudo -n poweroff || echo "== 스스로 끄기 실패(sudo). 밖에서 brev stop 해야 한다" >> "$LOG"); }
wait_fetch() { local n=0; while [ ! -f "$OUT/FETCHED" ] && [ "$n" -lt "$1" ]; do sleep 20; n=$((n + 20)); done; }
( exec 9>&-
  sleep "$HARD_SEC"
  echo "== $(date -Is) 시간 상한 ${HARD_SEC}초. 결과를 받아 가길 10분 기다린 뒤 끈다" >> "$LOG"
  touch "$OUT/TIMEOUT"; [ -f "$OUT/DONE" ] || echo "timeout" > "$OUT/DONE"
  wait_fetch 600; power_off ) &
WATCHDOG=$!
{
  echo "== $(date -Is) 시작 (v7)"
  nvidia-smi --query-gpu=name,memory.total --format=csv || true
  df -h ~ | tail -1 || true
  ls -la "$OUT"/*.npy 2>/dev/null || echo "문서 임베딩 파일이 안 보인다"
  PY=python3
  [ -x ~/kore_venv/bin/python ] && PY=~/kore_venv/bin/python || export PIP_BREAK_SYSTEM_PACKAGES=1
  "$PY" -m pip install -q -U "jinja2>=3.1" || true
  "$PY" -c "import jinja2; print('jinja2', jinja2.__version__)"
  export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  # 디스크가 모자라지 않게 이번에 안 쓰는 모델 캐시를 지운다(다시 받을 수 있는 파일뿐이다)
  for m in BAAI--bge-m3 BAAI--bge-reranker-v2-m3 Qwen--Qwen3-Embedding-0.6B Qwen--Qwen3-Reranker-0.6B Qwen--Qwen3-Reranker-4B; do rm -rf ~/.cache/huggingface/hub/models--$m; done
  df -h ~ | tail -1 || true
  ls -la "$OUT"/result_k3.json "$OUT"/v7_train.zip "$OUT"/v6_index.zip "$OUT"/khum.json 2>&1 || true
  K7MAX=$(( HARD_SEC - ($(date +%s) - START) - 1800 ))
  [ "$K7MAX" -lt 900 ] && K7MAX=900
  echo "---- v7 (새 단계는 ${K7MAX}초 안에서만 시작, 훈련 ${KORE_K7_TRAIN_SEC:-6000}초)"
  KORE_K7_MAX_SEC="$K7MAX" KORE_K7_TRAIN_SEC="${KORE_K7_TRAIN_SEC:-6000}" "$PY" ~/kore_job/kore_k7_job.py; c1=$?
  echo "== $(date -Is) 끝, 종료 코드 $c1"
  echo "$c1" > "$OUT/DONE"
} >> "$LOG" 2>&1
wait_fetch "$WAIT_FETCH_SEC"
echo "== $(date -Is) 결과를 받아 갔거나 기다릴 만큼 기다렸다. 끈다(AUTO_OFF=$AUTO_OFF)" >> "$LOG"
pkill -P "$WATCHDOG" 2>/dev/null; kill "$WATCHDOG" 2>/dev/null || true
power_off
