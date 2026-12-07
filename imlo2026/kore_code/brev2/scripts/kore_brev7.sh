#!/usr/bin/env bash
# KORE × NVIDIA Brev 도우미(v7: 재순위 모델 가르치기). WSL(Ubuntu) 터미널에서 쓴다.
#   check  : brev 로그인·인스턴스 상태 (돈 안 듦)
#   resume : 멈춰 둔 인스턴스를 켠다 (돈 나감. 사용자 허락 필요)
#   launch : job 파일을 올리고 백그라운드 실행
#   status : 진행 상황과 이번 실행 비용
#   fetch  : 결과 내려받기(result_k7.json, run7.log, 덧붙임 가중치) → results/<시각>/, results/latest/
#   verify : 받은 결과가 온전한지 검사(정답 없이). PASS가 나와야 끝난 것이다
#   stop   : 인스턴스 멈추기(지우지 않음)
#   watch  : 끝날 때까지 확인 → fetch → verify → stop. 상한을 넘으면 받고 멈춘다
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$HERE/config7.env"
STATE="$HERE/.state"; mkdir -p "$STATE" "$HERE/$RESULTS_DIR"
NAME="$INSTANCE_NAME"; REMOTE_OUT="kore_v5_step1"
die() { echo "오류: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "$1 이(가) 없다."; }
rexec() { brev exec "$NAME" "$1"; }
put() { scp -q -o StrictHostKeyChecking=accept-new "$1" "$NAME:$2" 2>/dev/null || brev copy "$1" "$NAME:$2"; }
get() { scp -q -o StrictHostKeyChecking=accept-new "$NAME:$1" "$2" 2>/dev/null || brev copy "$NAME:$1" "$2"; }
cost_line() {
  [ -f "$STATE/session_start" ] || { echo "이번 실행을 켠 기록 없음"; return; }
  python3 - "$STATE" "$SESSION_BUDGET_USD" "$SESSION_MAX_HOURS" "$PRIOR_SPENT_USD" <<'PY'
import sys, time, os
st, budget, maxh, prior = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
t0 = float(open(os.path.join(st, "session_start")).read())
end = os.path.join(st, "session_stop")
t1 = float(open(end).read()) if os.path.exists(end) and float(open(end).read()) > t0 else time.time()
pf = os.path.join(st, "price"); price = float((open(pf).read().strip() if os.path.exists(pf) else "") or 0.845)
h = (t1 - t0) / 3600; c = h * price
print(f"이번 실행 {h:.2f}시간, 시간당 {price:.2f}달러, 약 {c:.2f}달러 / 상한 {budget:.1f}달러·{maxh:.1f}시간 (단계 1까지 합치면 약 {prior + c:.1f}달러)")
open(os.path.join(st, "over"), "w").write("1" if (c >= budget or h >= maxh) else "0")
PY
}
case "${1:-}" in
check)
  need brev; need python3; need ssh
  brev org ls || die "로그인이 안 됐다. 'brev login'은 사용자가 직접 한다."
  brev ls || true
  ;;
resume)
  need brev
  brev ls | grep -w "$NAME" || die "$NAME 인스턴스가 안 보인다. 새로 만들지 말고 사용자에게 알린다."
  brev start "$NAME" || die "켜기 실패. 'brev start --help'로 문법을 확인한다."
  date +%s > "$STATE/session_start"; rm -f "$STATE/session_stop"
  brev refresh >/dev/null 2>&1 || true
  echo "켰다. 준비될 때까지 1~3분 걸릴 수 있다. 이어서 launch"
  ;;
launch)
  need brev
  brev refresh >/dev/null 2>&1 || true
  PRE=$(rexec "mkdir -p ~/kore_job ~/$REMOTE_OUT; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; ls -la ~/$REMOTE_OUT/docs_qemb8.npy ~/$REMOTE_OUT/docs_qemb.npy ~/$REMOTE_OUT/result_k3.json && echo FILES_OK; df -h ~ | tail -1; if pgrep -f 'kore_k[0-9a-z]+_job[.]py' >/dev/null; then echo JOB_RUNNING; else pkill -f 'run_job[0-9][.]sh'; rm -f ~/$REMOTE_OUT/DONE; fi; sudo -n true 2>/dev/null && echo SUDO_OK" 2>&1) || true
  echo "$PRE"
  echo "$PRE" | grep -q JOB_RUNNING && die "job이 아직 돈다. 새로 띄우지 말고 watch로 끝날 때까지 기다린다."
  echo "$PRE" | grep -q FILES_OK || die "명령을 못 보내거나 docs_qemb8.npy·docs_qemb.npy·result_k3.json이 없다. 실행하지 말고 사용자에게 알린다."
  echo "$PRE" | grep -q SUDO_OK || echo "주의: sudo -n이 안 된다. 인스턴스가 스스로 꺼지지 않는다. watch를 꼭 띄우고 끝나면 손으로 stop."
  [ -s "$STATE/price" ] || echo 0.845 > "$STATE/price"
  [ -f "$STATE/session_start" ] || date +%s > "$STATE/session_start"
  if [ ! -s "$HERE/kaggle/v7_train.zip" ] && [ "${ALLOW_SHORT_ONLY:-0}" != "1" ] && ! rexec "(test -s ~/$REMOTE_OUT/v7_train.zip || test -s ~/$REMOTE_OUT/train_k7.json) && echo HAVE_TRAIN" 2>/dev/null | grep -q HAVE_TRAIN; then
    die "kaggle/v7_train.zip(Kaggle에서 만든 교재)이 없다. 사용자에게 알린다. 짧은 질문만으로 가르치기로 사용자가 정했을 때만 ALLOW_SHORT_ONLY=1 을 붙인다."
  fi
  for f in v7_train.zip v6_index.zip; do [ -s "$HERE/kaggle/$f" ] && { put "$HERE/kaggle/$f" "$REMOTE_OUT/$f" || die "$f 올리기 실패"; echo "올림: $f"; }; done
  [ -s "$HERE/khum.json" ] && { put "$HERE/khum.json" "$REMOTE_OUT/khum.json" || die "khum.json 올리기 실패"; echo "올림: khum.json(사람 질문)"; }
  for f in kore_k7_job.py run_job7.sh; do put "$HERE/remote/$f" "kore_job/$f" || die "$f 올리기 실패"; done
  rexec "KORE_HARD_SEC=$HARD_SEC KORE_K7_TRAIN_SEC=$TRAIN_SEC nohup bash ~/kore_job/run_job7.sh > /dev/null 2>&1 &" || die "실행 실패"
  sleep 25
  rexec "tail -n 6 ~/$REMOTE_OUT/run7.log" || true
  echo "돌기 시작했다. watch로 지켜본다."
  ;;
status)
  need brev
  rexec "tail -n 4 ~/$REMOTE_OUT/run7.log 2>/dev/null; echo; echo DONE=\$(cat ~/$REMOTE_OUT/DONE 2>/dev/null)" || echo "(인스턴스 응답 없음: 꺼졌을 수 있다. brev ls로 본다)"
  cost_line
  ;;
fetch)
  need brev
  TS=$(date +%Y%m%d_%H%M); D="$HERE/$RESULTS_DIR/$TS"; mkdir -p "$D"
  get "$REMOTE_OUT/result_k7.json" "$D/result_k7.json" || { sleep 20; get "$REMOTE_OUT/result_k7.json" "$D/result_k7.json"; } || die "result_k7.json 내려받기 실패(인스턴스가 꺼졌으면 resume 뒤 다시 fetch. launch는 하지 않는다)"
  get "$REMOTE_OUT/run7.log" "$D/run7.log" || true
  mkdir -p "$D/adapter_k7"; for f in adapter_config.json adapter_model.safetensors state.json; do get "$REMOTE_OUT/adapter_k7/$f" "$D/adapter_k7/$f" || echo "(덧붙임 가중치 $f 는 못 받았다. 인스턴스 디스크에는 남아 있다)"; done
  rexec "touch ~/$REMOTE_OUT/FETCHED" || true
  rm -rf "$HERE/$RESULTS_DIR/latest"; cp -r "$D" "$HERE/$RESULTS_DIR/latest"
  echo "저장: $D (같은 것을 $RESULTS_DIR/latest 에도)"
  ;;
verify)
  python3 "$HERE/scripts/verify_k7.py" "$HERE/$RESULTS_DIR/latest"
  ;;
stop)
  need brev
  brev stop "$NAME" && echo "멈췄다(디스크는 남아 있음)"; date +%s > "$STATE/session_stop"
  ;;
watch)
  need brev
  while true; do
    echo "===== $(date '+%m-%d %H:%M')"
    OUTS=$(rexec "tail -n 2 ~/$REMOTE_OUT/run7.log 2>/dev/null; echo; echo DONE=\$(cat ~/$REMOTE_OUT/DONE 2>/dev/null)" 2>&1) || OUTS="(응답 없음)"
    echo "$OUTS"; cost_line
    if echo "$OUTS" | tr -d '\r' | grep -q "^DONE=[0-9t]"; then
      echo "끝났다. 내려받는다."; bash "$0" fetch && bash "$0" verify
      [ "$AUTO_STOP" = "1" ] && bash "$0" stop
      break
    fi
    if [ "$(cat "$STATE/over" 2>/dev/null)" = "1" ]; then
      echo "상한에 닿았다. 끝난 데까지 받고 멈춘다."; bash "$0" fetch || true; bash "$0" verify || true; bash "$0" stop
      break
    fi
    sleep $((POLL_MIN * 60))
  done
  ;;
*) sed -n '2,11p' "$0" ;;
esac
