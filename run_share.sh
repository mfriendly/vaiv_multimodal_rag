#!/bin/bash
# 외부 테스터용 share 모드 런처. 데모 서버(run_demo_fixed.sh, 기본 7863)를 건드리지 않는다.
set -e
cd "$(dirname "$0")"
PORT="${PORT:-7864}"
SNAP="${SNAP:-}"   # collection_snapshots/ 안의 스냅샷 파일명. 데이터는 저장소에 없음
SCEN="${SCEN:-a_lab_fire}"
SCALE="${SCALE:-0.2}"
# USER는 셸이 이미 쓰는 변수라 USER_PROFILE로 받는다.
USER="${USER_PROFILE:-user_demo}"
# 기사만 노출. SECTIONS=news,sns 또는 SECTIONS=sns 로 SNS 섹션을 되살릴 수 있다.
SECTIONS="${SECTIONS:-news}"
NEWS_SOURCE="${NEWS_SOURCE:-auto}"
NEWS_GATE="${NEWS_GATE:-on}"
NEWS_SUMMARY="${NEWS_SUMMARY:-on}"
TAG="[share]"
. ./_common.sh

# run_demo_fixed.sh와 달리 pkill을 쓰지 않는다. 이 포트만 비어 있는지 확인하고,
# 사용 중이면 다른 프로세스를 죽이지 않고 그냥 종료한다.
if command -v ss >/dev/null 2>&1; then
  PORT_BUSY=$(ss -ltn "sport = :$PORT" 2>/dev/null | grep -c ":$PORT" || true)
else
  PORT_BUSY=$(netstat -ltn 2>/dev/null | grep -c ":$PORT " || true)
fi
if [ "$PORT_BUSY" -gt 0 ]; then
  echo "[share] 포트 $PORT 이(가) 이미 사용 중입니다. 다른 프로세스를 종료하지 않고 중단합니다."
  echo "[share] 다른 포트로 실행하려면: PORT=7865 bash run_share.sh"
  exit 1
fi

sensor_probe
[ -n "$SNAP" ] && [ -f "collection_snapshots/$SNAP" ] || { echo "[share] 스냅샷 없음: $SNAP"; exit 1; }

# Milvus Lite는 db 파일 하나를 한 프로세스만 연다. 데모 서버와 동시에 띄우려면 사본이 필요하다(≈1MB).
DB="${DB:-db/fire_share.db}"
if [ ! -f "$DB" ] || [ db/fire.db -nt "$DB" ]; then
  cp db/fire.db "$DB"
  echo "[share] db 사본 생성: $DB (데모 서버와 Milvus 락 충돌 방지)"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
echo "[share] port=$PORT scenario=$SCEN snapshot=$SNAP scale=$SCALE user=$USER sections=$SECTIONS db=$DB share=on news=$NEWS_SOURCE gate=$NEWS_GATE summary=$NEWS_SUMMARY"
echo "[share] 데모 서버(7863)는 건드리지 않습니다."

# 공개 URL이 찍히면 눈에 띄게 한 번 더 출력한다.
POLL_INTERVAL="${POLL_INTERVAL:-10}" stdbuf -oL -eL python app.py "$PORT" \
  --scenario "$SCEN" \
  --pin-snapshot "$SNAP" \
  --event-scale "$SCALE" \
  --user "$USER" \
  --panel-sections "$SECTIONS" \
  --news-source "$NEWS_SOURCE" \
  --news-incident-gate "$NEWS_GATE" \
  --news-summary "$NEWS_SUMMARY" \
  --secrets "$SECRETS" \
  --db "$DB" \
  --share \
  "$@" 2>&1 | while IFS= read -r line; do
    printf '%s\n' "$line"
    case "$line" in
      *gradio.live*|*"PUBLIC SHARE URL"*)
        url=$(printf '%s\n' "$line" | grep -oE 'https://[A-Za-z0-9./-]+\.gradio\.live' | head -1)
        [ -n "$url" ] && { echo; echo "==================================================="; \
                           echo "  외부 테스터 접속 주소: $url"; \
                           echo "==================================================="; echo; }
        ;;
    esac
  done
