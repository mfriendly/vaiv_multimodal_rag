#!/bin/bash
# run_demo_fixed.sh / run_share.sh 공통 블록. 호출 측이 TAG를 설정한 뒤 source 한다.
# 1) SENSOR_MODE 검증  2) Kakao 키 로딩  3) sensor_probe 함수(호출 측이 원하는 시점에 실행)

# 앱의 시각은 전부 naive datetime.now()라 프로세스 TZ를 따른다. 서버 기본값은 UTC.
export TZ="${TZ:-Asia/Seoul}"

SENSOR_MODE="${SENSOR_MODE:-jsonl}"
case "$SENSOR_MODE" in
  jsonl|live) ;;
  *) echo "$TAG SENSOR_MODE 값이 올바르지 않습니다: $SENSOR_MODE (jsonl 또는 live)"; exit 1 ;;
esac

# 비밀값은 config/secrets.yaml 한 곳에서만 읽는다. 여기서는 파일 존재만 확인하고,
# 키별 검증(빈 값·형식·권한)은 app.py가 기동 시 secrets_loader로 수행한다.
SECRETS="${SECRETS:-config/secrets.yaml}"
[ -f "$SECRETS" ] || {
  echo "$TAG 비밀 설정 파일이 없습니다: $SECRETS"
  echo "$TAG   mkdir -p config && cp config/secrets.example.yaml $SECRETS && chmod 600 $SECRETS"
  exit 1
}

sensor_probe() {
  BAK="endpoint.json.bak"
  LIVE="endpoint.json"
  SRC=""
  [ -f "$LIVE" ] && SRC="$LIVE"
  [ -z "$SRC" ] && [ -f "$BAK" ] && SRC="$BAK"
  if [ "$SENSOR_MODE" != "live" ]; then
    [ -f "$LIVE" ] && mv "$LIVE" "$BAK"
    echo "$TAG 센서 스트림 무시 (기본) → jsonl 재생 모드 | 실시간 시연은 SENSOR_MODE=live"
  elif [ -z "$SRC" ]; then
    echo "$TAG endpoint 설정 파일이 없습니다 (endpoint.json, $BAK 모두 없음) → jsonl 재생 모드"
  else
    set +e
    read BASE DEV WIN < <(python -c "
import json
d = json.load(open('$SRC')).get('sensor', {})
print(d.get('base_url', ''), d.get('device_id', ''), d.get('window', 10))
")
    set -e
    if [ -z "$BASE" ]; then
      echo "$TAG endpoint 설정에서 base_url을 읽지 못했습니다 ($SRC) → jsonl 재생 모드"
      [ -f "$LIVE" ] && mv "$LIVE" "$BAK"
    else
      EP_URL="$BASE/sensor/latest"
      set +e
      HTTP=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout 3 --max-time 8 \
        -X POST "$EP_URL" -H "Content-Type: application/json" \
        -d "{\"device_id\":\"$DEV\",\"window\":$WIN}" 2>/dev/null)
      RC=$?
      set -e
      if [ "$RC" = "0" ] && [ "$HTTP" = "200" ]; then
        [ -f "$BAK" ] && mv "$BAK" "$LIVE"
        echo "$TAG 실시간 센서 endpoint 연결됨 (HTTP 200) → endpoint 모드 | $BASE | device=$DEV"
      else
        [ -f "$LIVE" ] && mv "$LIVE" "$BAK"
        case "$RC" in
          0)  echo "$TAG endpoint가 응답했지만 HTTP $HTTP 입니다 ($EP_URL) → jsonl 재생 모드" ;;
          7)  echo "$TAG endpoint 연결 거부 — 서버 미기동이거나 포트가 닫혀 있습니다 ($EP_URL) → jsonl 재생 모드" ;;
          28) echo "$TAG endpoint 응답 시간 초과 — 연결 3초/전체 8초 안에 응답 없음 ($EP_URL) → jsonl 재생 모드" ;;
          6)  echo "$TAG endpoint 호스트 이름을 찾지 못했습니다 ($EP_URL) → jsonl 재생 모드" ;;
          *)  echo "$TAG endpoint 확인 실패 (curl 종료코드 $RC) ($EP_URL) → jsonl 재생 모드" ;;
        esac
      fi
    fi
  fi
}
