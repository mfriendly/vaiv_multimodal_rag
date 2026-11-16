#!/bin/bash
set -e
cd "$(dirname "$0")"
PORT="${PORT:-7863}"
SNAP="${SNAP:-}"   # collection_snapshots/ 안의 스냅샷 파일명. 데이터는 저장소에 없음
SCEN="${SCEN:-a_lab_fire}"
SCALE="${SCALE:-0.2}"
# USER는 셸이 이미 쓰는 변수라 USER_PROFILE로 받는다.
USER="${USER_PROFILE:-user_demo}"
# 데모는 기사만. SECTIONS=news,sns 또는 SECTIONS=sns 로 SNS 섹션을 되살릴 수 있다.
SECTIONS="${SECTIONS:-news}"
NEWS_SOURCE="${NEWS_SOURCE:-auto}"
NEWS_GATE="${NEWS_GATE:-on}"
NEWS_SUMMARY="${NEWS_SUMMARY:-on}"
TAG="[demo]"
. ./_common.sh
pkill -f app.py || true
sleep 1
sensor_probe
[ -n "$SNAP" ] && [ -f "collection_snapshots/$SNAP" ] || { echo "[demo] 스냅샷 없음: $SNAP"; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
echo "[demo] port=$PORT scenario=$SCEN snapshot=$SNAP scale=$SCALE user=$USER sections=$SECTIONS news=$NEWS_SOURCE gate=$NEWS_GATE summary=$NEWS_SUMMARY"
POLL_INTERVAL="${POLL_INTERVAL:-5}" python app.py "$PORT" \
  --scenario "$SCEN" \
  --pin-snapshot "$SNAP" \
  --event-scale "$SCALE" \
  --user "$USER" \
  --panel-sections "$SECTIONS" \
  --news-source "$NEWS_SOURCE" \
  --news-incident-gate "$NEWS_GATE" \
  --news-summary "$NEWS_SUMMARY" \
  --secrets "$SECRETS" \
  "$@"