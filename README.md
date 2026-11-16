# MMRRM — 멀티모달 RAG 재난 대응 챗봇

IoT 센서 스트림, 실시간 뉴스, SNS 수집 데이터를 함께 근거로 삼아 재난 상황을 안내하는
한국어 챗봇입니다. 텍스트와 이미지를 각각 임베딩해 Milvus에서 검색하고(late fusion),
센서 수치·주변 사건 정보를 프롬프트에 합쳐 답변을 만듭니다.

## 구조

```
app.py              Gradio UI, 콜백 전체, 센서 PUSH 수신용 FastAPI 엔드포인트
searcher.py         Milvus 검색(GradioSearcher), 사용자 프로필
answer_generator.py 프롬프트 규칙, 시나리오 이벤트, 3계층 답변 생성
sensor_client.py    센서 jsonl 재생 / HTTP 엔드포인트 폴링
social_api.py       SNS 수집 API 클라이언트 (엔드포인트 / 스냅샷 / 목)
news_client.py      뉴스 수집기 래퍼 — 신선도·중복·제외 패턴 필터
news_location.py    기사 본문에서 행정구역 추출 + 좌표 변환
geo_utils.py        Kakao Local API 지오코딩, 거리 계산
report_parser.py    수집 결과 마크다운 → 헤드라인 항목 파싱
scenarios_v4.py     시연 시나리오 정의
```

센서 데이터 경로는 두 가지입니다. **Pull**은 타이머가 주기적으로 가져오는 방식으로,
`endpoint.json`이 있으면 HTTP 엔드포인트를, 없으면 환경변수 `SENSOR_JSONL`이 가리키는 jsonl
재생을 씁니다(기본값 `sensor_data/sensor_sample_labeled.jsonl`, 저장소에는 없음).
**Push**는 `POST /sensor/alert`로 외부에서 보내주는 방식이며 같은 포트에 마운트됩니다.

## 설치

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Python 3.11 기준입니다. Gradio 6 API를 쓰므로 5 이하에서는 동작하지 않습니다.

## 비밀 설정

모든 API 키는 **`config/secrets.yaml` 한 파일**에서만 읽습니다. 환경변수나 별도 키 파일을
읽는 경로는 없습니다.

```bash
mkdir -p config
cp config/secrets.example.yaml config/secrets.yaml
chmod 600 config/secrets.yaml
# 편집기로 열어 필요한 키를 채웁니다
```

`openai_api_key`는 UI 기본 LLM이 GPT이므로 **항상 필요**합니다. 비워 두면 기동이
다음과 같이 멈춥니다(값은 출력되지 않습니다).

```
비밀 값 'openai_api_key' 이 비어 있습니다. GPT 답변 생성에 필요합니다.
  config/secrets.yaml 의 'openai_api_key' 항목을 채우세요.
```

키를 채운 다음에는 DB 파일이 있어야 기동합니다. 클론 직후라면 아래 "빠른 시작"의
`init_db.py`를 먼저 실행하세요.

`config/secrets.example.yaml`에 키 이름과 용도가 한 줄씩 적혀 있습니다. 쓰지 않는 기능의
키는 비워 두면 됩니다. 경로를 바꾸려면 `--secrets 경로`를 주세요.

기동 시 **현재 인자로 켜진 기능에 필요한 키만** 검사합니다. 예를 들어
`--news-source off`로 실행하면 Naver·Kakao 키는 요구하지 않습니다. 파일이 없거나 값이
비어 있으면 한국어 오류로 알려주고, 값 자체는 로그나 오류 메시지에 절대 출력하지 않습니다.
파일이 그룹/타인에게 읽기 가능하면 경고만 하고 실행은 계속합니다.

## 빠른 시작 (합성 예시 데이터)

클론 직후 UI를 띄워 보려면 (위 "비밀 설정"에서 `openai_api_key`를 먼저 채워야 합니다):

```bash
python init_db.py --db db/fire.db          # Milvus DB 생성 + 합성 매뉴얼 예시 8건
SENSOR_JSONL=sensor_data/sample.jsonl \
python app.py 7860 \
  --news-source off \
  --pin-snapshot collection_sample_synthetic.json
```

> **저장소에 들어 있는 `sensor_data/sample.jsonl`과
> `collection_snapshots/collection_sample_synthetic.json`은 지어낸 예시입니다.**
> 실제 측정값이나 실제 수집 결과가 아니며, 스키마와 동작 확인 용도로만 만들었습니다.
> 기사·SNS 본문은 모두 가상이고 링크는 `example.invalid`를 가리킵니다.

샘플 센서 파일은 40행(행당 60샘플 윈도우)이고, 22~29행이 이상 구간(`anomaly_flag: true`)이라
PM2.5/PM10이 임계값을 넘어가는 전환을 화면에서 볼 수 있습니다. 결측 센티널(`-1`),
동작하지 않는 채널(`MQ131_O3_ppb` = `2147483647`), 포화(`CO_SEN0564_raw` ≤ 4095)도
실제 스키마와 같게 들어 있습니다.

매뉴얼 DB(`disaster_manual`)에는 `[가상 예시]`로 표시한 직접 작성 문단 8건(`seed/synthetic_manual.json`, 실제 기관 매뉴얼 아님)이 들어가며, 실제 문서를 쓰려면 `python scripts/build_synthetic_manual.py --input 문서.jsonl --out seed/my_manual.json`으로 벡터를 만들고, `init_db.py`는 기존 파일을 덮어쓰지 않으므로 `db/fire.db`를 지운 뒤 `python init_db.py --db db/fire.db --seed seed/my_manual.json`으로 넣습니다(문서.jsonl은 한 줄에 `{"doc_id", "title", "content"}` 하나).

## 실행

```bash
python app.py 7860 --news-source off
```

클론 직후에는 기본 센서 파일(`sensor_data/sensor_sample_labeled.jsonl`)이 없으므로 이 명령은
센서 없이 뜨고 로그에 `Sensor source unavailable` 경고가 남습니다. 합성 샘플을 재생하려면
"빠른 시작"처럼 `SENSOR_JSONL=sensor_data/sample.jsonl`을 앞에 붙입니다.

주요 옵션:

| 옵션 | 기본 | 설명 |
|---|---|---|
| `--scenario` | `alert_excel_fire` | 초기 시나리오 |
| `--news-source` | `auto` | `off` / `fixture` / `api` / `auto` |
| `--panel-sections` | `news` | 우측 패널 섹션 (`news,sns`) |
| `--db` | `db/fire.db` | Milvus 파일 (한 파일당 한 프로세스) |
| `--incident-radius-km` | `5.0` | 재난 반영 반경 |

`run_demo_fixed.sh` / `run_share.sh`는 시연용 래퍼이며 위 옵션을 묶어 호출합니다.
`SENSOR_MODE=jsonl`(기본)은 센서 스트림을 무시하고 녹화를 재생하고, `live`는 엔드포인트가
200을 주면 실시간으로 붙고 아니면 재생으로 돌아갑니다.

## 테스트

`pytest`는 런타임에 필요하지 않아 `requirements.txt`에 포함하지 않았습니다. 테스트를
돌리려면 따로 설치합니다.

```bash
pip install pytest
python -m pytest tests/ -q
```

DB 파일은 필요하지 않습니다. `config/secrets.yaml`이 없거나 `openai_api_key`가 비어
있으면 실제 LLM을 호출하는 테스트 2건은 건너뜁니다(**5 passed, 3 skipped**). 키가 있으면
그 2건이 OpenAI를 실제로 호출하므로 비용이 발생합니다(**7 passed, 1 skipped**).

`test_sensor_handler_with_mock`은 항상 건너뜁니다. 테스트 대상인 `SensorHandler`가 현재
코드에 없기 때문입니다.

## 포함되지 않은 데이터

저장소에는 **합성 예시만** 들어 있습니다(`sensor_data/sample.jsonl`,
`collection_snapshots/collection_sample_synthetic.json`, `seed/synthetic_manual.json`).
실제 데이터는 아래 형식으로 직접 준비해야 합니다.

### `sensor_data/*.jsonl` — 센서 시계열

한 줄에 JSON 한 건. 한 건이 한 윈도우(기본 60초)입니다.

```json
{
  "id": "synthetic-sample-row0000",
  "event_id": "...",
  "modality": "sensor",
  "window": { "start": 1800000000, "end": 1800000060, "size": 60 },
  "metadata": {
    "location": { "lat": 37.5665, "lon": 126.9387 },
    "anomaly_flag": false,
    "disaster_type": { "main_tag": null, "sub_tag": null },
    "sensor": { "device_id": "SAMPLE_DEVICE_0001", "sampling_hz": 1, "units": { "...": "..." } },
    "updated_at": 1800000060
  },
  "data": {
    "PM2.5": [6, 8, ...], "PM10": [12, 14, ...], "CO2": [578, 596, ...],
    "Temperature": [...], "Humidity": [...]
  }
}
```

값은 `sensor_data/sample.jsonl` 첫 행(합성)에서 가져온 것입니다. 이상 구간 행은
`disaster_type`이 `{ "main_tag": "fire", "sub_tag": "indoor_smoke" }`처럼 채워집니다.

`data`의 각 채널은 윈도우 안의 샘플 배열입니다. 결측은 `-1`,
센서 미동작 채널은 `2147483647`로 들어올 수 있으며 통계에서 제외됩니다.
`metadata.anomaly_flag`가 이상 구간 라벨입니다.

### `collection_snapshots/*.json` — SNS/뉴스 수집 스냅샷

```json
{
  "metadata": { "location": "...", "collected_at": "..." },
  "reports": { "news": "마크다운 문자열", "sns": "마크다운 문자열" },
  "incidents": [
    { "incident_type": "fire", "location_text": "...", "source": "...",
      "summary": "...", "confidence": 0.8, "latitude": 37.5, "longitude": 127.0 }
  ]
}
```

`incidents[]`에는 제목·URL·시각이 없습니다. 기사 제목과 링크는 `reports.news`
마크다운 안에만 있으며 `report_parser.py`가 파싱합니다. URL이 없는 스냅샷도 있습니다.

### `db/fire.db` — Milvus Lite

컬렉션 두 개를 씁니다.

| 컬렉션 | 검색 벡터 | 내용 |
|---|---|---|
| `disaster_manual` | 768d (ko-sroberta) | 재난 대응 매뉴얼 텍스트 |
| `sensor_vision` | 768d (ko-sroberta) | 센서 구간 이미지. CLIP 512d 벡터는 `image_embedding` 필드에 따로 저장 |

텍스트 검색이 두 컬렉션을 같은 768d 벡터로 함께 검색하므로, 두 컬렉션의 검색 벡터
차원이 다르면 질의가 `vector dimension mismatch`로 실패합니다.

직접 만들려면:

```bash
# 매뉴얼 텍스트 → disaster_manual 컬렉션 (위 "빠른 시작"의 --input / --seed 참고)
# init_db.py 가 DB 파일을 새로 만들므로 가장 먼저 실행합니다
python init_db.py --db db/fire.db --seed seed/my_manual.json

# 센서 구간 이미지 → sensor_vision 컬렉션
python build_image_db.py \
  --vision-jsonl sensor_data/vision_labeled.jsonl \
  --image-root sensor_data \
  --db db/fire.db --collection sensor_vision

# 센서+비전 결합 컬렉션
python build_sensor_vision_db.py --help
```

Milvus Lite는 db 파일 하나를 한 프로세스만 열 수 있으므로, 두 인스턴스를 동시에 띄우려면
`--db`로 사본 경로를 주세요.

### 뉴스 수집기

실시간 기사 수집은 별도 패키지 `news_api_collector`(네이버 검색 API 래퍼)에 의존하며
이 저장소에는 포함되어 있지 않습니다. 없으면 `--news-source fixture` 또는 `off`로
실행하고, 쓰려면 패키지를 루트에 두고 `NAVER_*` 키를 설정하세요.

## 자기 데이터로 돌리기

```bash
export SENSOR_JSONL=/path/to/your_sensor.jsonl
export SOCIAL_SNAPSHOT_DIR=/path/to/snapshots
python app.py 7860 --db /path/to/your.db --news-source off
```

사용자 위치·프로필은 `searcher.py`의 `USER_PROFILES`에서 바꿉니다.
