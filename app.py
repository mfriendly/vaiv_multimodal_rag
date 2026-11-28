"""
Disaster RAG Chatbot - Gradio UI (2-Screen + System Events)

Screen 1: 설정 로비
Screen 2: 순수 채팅 (시스템 이벤트 자동 주입)

Usage:
    python app.py [PORT]
"""

import sys
import logging
import os
import json
import hashlib
import html
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

import matplotlib
matplotlib.use("Agg")  # headless backend; must run before pyplot is used
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from fastapi import FastAPI, Request

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).parent
DEFAULT_DB = str(PROJECT_DIR / "db" / "fire.db")
DEFAULT_COLLECTIONS = "disaster_manual,sensor_vision"
DEFAULT_LORA_DIR = str(PROJECT_DIR / "output_e1_full" / "lora_best")
DEFAULT_PROJ_PATH = str(PROJECT_DIR / "output_e1_full" / "projector_best.pt")

SENSOR_SOURCE = os.environ.get("SENSOR_SOURCE", "jsonl")
SENSOR_JSONL = os.environ.get("SENSOR_JSONL", str(PROJECT_DIR / "sensor_data" / "sensor_sample_labeled.jsonl"))
SENSOR_ENDPOINT = os.environ.get("SENSOR_ENDPOINT", "")
SENSOR_DEVICE = os.environ.get("SENSOR_DEVICE", "")
POLL_INTERVAL = int(os.environ.get("POLL_INTERVAL", "10"))

SOCIAL_SOURCE = os.environ.get("SOCIAL_SOURCE", "snapshot")
SOCIAL_ENDPOINT = os.environ.get("SOCIAL_ENDPOINT", "http://localhost:8001")
SOCIAL_LOCATION = os.environ.get("SOCIAL_LOCATION", "대한민국")
SOCIAL_SNAPSHOT_DIR = os.environ.get("SOCIAL_SNAPSHOT_DIR", str(PROJECT_DIR / "collection_snapshots"))
ENDPOINT_CONFIG = PROJECT_DIR / "endpoint.json"
SOCIAL_POLL_INTERVAL = int(os.environ.get("SOCIAL_POLL_INTERVAL", "600"))


import secrets_loader

import gradio as gr

from searcher import USER_PROFILES, get_user_context, GradioSearcher
from answer_generator import (
    ThreeLayerAnswerGenerator, _mock_stepwise_answer,
    SYSTEM_EVENTS, content_to_text,
)
from sensor_context import (
    gather_realtime_context, format_realtime_context_for_prompt,
    get_sensor_summary_text, MISSING_SENTINEL,
)
from social_handler import SocialHandler, summarize_collect
from social_api import SocialAPIClient
from sensor_client import SensorAPIClient
from geo_utils import get_distance_info, get_coordinates, haversine
from scenarios_v4 import CHATBOT_SCENARIOS_ADD
from report_parser import parse_news, parse_sns
import news_client


chatbot_searcher: Optional[GradioSearcher] = None
answer_gen: Optional[ThreeLayerAnswerGenerator] = None
_sensor_client: Optional[SensorAPIClient] = None
_social_client: Optional[SocialAPIClient] = None
_social_cache: Dict[str, Any] = {"data": None}
_last_sensor: Dict[str, Any] = {"data": None}
_last_anomaly_state: Dict[str, Any] = {"anomaly": False}
_chat_start_time: Dict[str, Any] = {"t": None}  # 대화 시작 시각 (SYSTEM_EVENTS 시간 기반 트리거용)
_EVENT_SCALE: Dict[str, float] = {"v": 1.0}  # trigger_after_seconds 배율 (--event-scale). 비교 시점에만 곱함.
_INCIDENT_RADIUS_KM: Dict[str, float] = {"v": 5.0}  # incident 거리 게이트 (--incident-radius-km)
_PIN_SNAPSHOT: Dict[str, str] = {"v": ""}  # 고정할 스냅샷 파일명 (--pin-snapshot). 빈 값이면 기존 순차 재생.
# Milvus Lite는 한 파일을 한 프로세스만 연다. 두 번째 인스턴스(예: share 모드)는 --db로 사본을 지정해야 한다.
_DB_FILE: Dict[str, str] = {"v": DEFAULT_DB}
_PANEL_SECTION_TOKENS = ("news", "sns")
_PANEL_SECTION_LABELS = {"news": "기사", "sns": "SNS"}
_PANEL_SECTIONS: Dict[str, tuple] = {"v": _PANEL_SECTION_TOKENS}  # 패널 표시 섹션 (--panel-sections)
# 센서 replay 시작 행 강제 지정 (--start-row). None이면 시나리오의 start_row를 쓴다.
_START_ROW: Dict[str, Optional[int]] = {"v": None}
# 기사 패널 설정(--news-*)과 캐시. SNS(_social_cache)와 달리 뉴스는 자체 타이머로 갱신된다.
# items: 렌더할 항목 리스트, error: 채워져 있으면 빈 상태 대신 이 문구를 보여준다.
_NEWS_CFG: Dict[str, Any] = {}
_NEWS_CACHE: Dict[str, Any] = {"items": [], "error": "", "fallback": ""}
# 패널 렌더는 타이머에서도 불려 user_id 인자를 받을 수 없다. on_start가 유효 사용자를 여기에 적어둔다.
_ACTIVE_USER: Dict[str, Optional[str]] = {"v": None}
_NEWS_RADIUS_KM: Dict[str, float] = {"v": 10.0}  # 기사 거리 표시 반경 (--news-radius-km)


def _seek_scenario_row(scenario_key: str) -> None:
    """시나리오별 센서 replay 시작 행으로 이동한다.

    질의형은 '확인된 위험 없음'을 말하므로 화재 이전 정상 구간(8000)에서 시작해야 하고,
    알림형은 전환 직전(8570)에서 시작해 정상->fire 전환이 화면에 보이게 한다.
    이 seek이 없으면 이전 알림형 실행이 남긴 커서(8575+) 때문에 질의형 화면이 본문과 모순된다.
    endpoint 모드는 실시간 데이터라 되감을 수 없으므로 아무것도 하지 않는다."""
    if _sensor_client is None or _sensor_client.source != "jsonl":
        return
    row = _START_ROW["v"]
    if row is None:
        row = CHATBOT_SCENARIOS.get(scenario_key, {}).get("start_row")
    if row is None:
        return
    _sensor_client.seek(row)
    logger.info(f"Sensor replay seek: {scenario_key} -> row {row}")


def _panel_title() -> str:
    """아코디언 제목을 실제 표시 섹션과 일치시킨다 (예: sns만 켜면 'SNS')."""
    names = [_PANEL_SECTION_LABELS[t] for t in _PANEL_SECTION_TOKENS if t in _PANEL_SECTIONS["v"]]
    return " · ".join(names) if names else "기사 · SNS"

# 센서팀(강예성) PUSH 수신 버퍼: HTTP 핸들러는 여기에 저장만 하고,
# 이미 돌고 있는 poll timer tick이 이를 집어 화면에 반영한다 (inbound HTTP는 특정 세션 화면을 직접 갱신 못 함).
_pushed_alert: Dict[str, Any] = {"data": None}

# Gradio를 mount할 FastAPI 앱. 푸시 수신 라우트를 여기에 등록한다 (UI와 같은 포트/프로세스).
fastapi_app = FastAPI()


@fastapi_app.post("/sensor/alert")
async def sensor_alert(request: Request):
    """센서팀 PUSH 수신: pull 엔드포인트와 동일한 센서 JSON을 버퍼에 저장만 한다 (LLM 호출 X).
    실제 표시는 다음 poll tick(≤5s)이 _pushed_alert를 소비하며 수행."""
    payload = await request.json()
    _pushed_alert["data"] = payload
    return {"status": "received",
            "anomaly": bool(payload.get("metadata", {}).get("anomaly_flag", False))}

_TREND_MAXLEN = 15  # last 15 sensor updates (endpoint=1/min -> ~15 min; jsonl -> denser)
_sensor_trend = {"label": [], "pm25": [], "pm10": [], "co2": [], "last_eid": None}
# _sensor_trend는 모듈 전역이라 탭을 여러 개 열면 tick이 겹쳐 들어온다. _trend_push가 label을
# 먼저 append하므로, 그 틈에 읽으면 label 16 vs 값 15로 길이가 어긋나 ValueError가 나고
# Gradio가 "An error occurred." 토스트를 띄운다. 쓰기와 스냅샷을 같은 락으로 묶는다.
_trend_lock = threading.Lock()

# 채널 선 색. 임계 구간 배경(초록/노랑/빨강)과 색상군이 겹치지 않도록 파랑·마젠타·틸로 잡고,
# dataviz validate_palette.js(light)로 검증했다: 명도대·채도하한·정상시야 분리(ΔE 26.4)·대비 모두 PASS.
TREND_LINE_COLORS = {"PM2.5": "#2b5fd0", "PM10": "#c22e8a", "CO2": "#00a08a"}
# 상태 팔레트는 구간 표시 전용. 게이지 zone 이름(safe/warn/danger)과 키를 맞춘다.
TREND_BAND_COLORS = {"safe": "#0ca30c", "warn": "#fab219", "danger": "#d03b3b"}
# 위험 구간이 축의 86%를 차지하므로(임계 35 vs 축 250) 같은 농도로 칠하면 정상 상태에서도
# 화면이 붉게 보인다. 위험 배경은 가장 옅게 두고, 경보는 선·마커 색이 지게 한다.
TREND_BAND_ALPHA = {"safe": 0.13, "warn": 0.16, "danger": 0.07}
TREND_AXIS_COLOR = "#c8ccd0"
TREND_GRID_COLOR = "#d7dbe0"
# 단위가 GAUGE_THRESHOLDS에서 오는데 ㎍/㎥는 CJK 호환 글리프다. 글리프 보유 현황:
# Noto Sans CJK KR 전부 / NanumGothic은 µ 없음 / Arial·DejaVu Sans는 ㎍㎥·한글 모두 없음.
# 라틴 폰트를 쓰면 단위가 □로 나오므로 CJK 폰트를 통째로 쓴다(패밀리 혼용 금지).
TREND_FONT_PREFS = ("Noto Sans CJK KR", "NanumGothic", "Arial", "Liberation Sans", "DejaVu Sans")
_TREND_CFG: Dict[str, Any] = {
    "format": "png", "dpi": 200, "figsize": (5.0, 4.0), "co2_ratio": 1.0,
    "ylim": {}, "font": "", "resolved_font": "", "time_format": "auto",
}


def _trend_push(sensor_json: Optional[Dict[str, Any]]) -> None:
    """센서 업데이트 1건당 1포인트만 누적 (event_id로 중복 제거).
    엔드포인트는 1분에 1회 갱신인데 poll timer는 5초마다 tick하므로, 같은 event_id면 skip한다."""
    if sensor_json is None:
        return
    data = sensor_json.get("data", {})
    def _avg(key):
        vals = [v for v in data.get(key, []) if isinstance(v, (int, float)) and abs(v) < 2_000_000_000]
        return sum(vals) / len(vals) if vals else None
    # x축은 도착 벽시계(KST). payload의 metadata.updated_at은 jsonl 10074행 전체가 서로 다른 값
    # 2개뿐(파일 적재 시각)이라 시간축으로 쓸 수 없다. 서버 TZ가 UTC라 KST를 명시한다.
    stamp = datetime.now(news_client.KST)
    pm10, co2, pm25 = _avg("PM10"), _avg("CO2"), _avg("PM2.5")
    eid = sensor_json.get("event_id")
    with _trend_lock:
        if eid is not None and eid == _sensor_trend["last_eid"]:
            return  # same sensor update (endpoint 1/min vs 5s tick) -> skip duplicate
        _sensor_trend["last_eid"] = eid
        _sensor_trend["label"].append(stamp)
        _sensor_trend["pm10"].append(pm10)
        _sensor_trend["co2"].append(co2)
        _sensor_trend["pm25"].append(pm25)
        for k in ("label", "pm25", "pm10", "co2"):
            if len(_sensor_trend[k]) > _TREND_MAXLEN:
                _sensor_trend[k] = _sensor_trend[k][-_TREND_MAXLEN:]


def _resolve_trend_font() -> str:
    """그림에 쓸 폰트 패밀리 하나를 고른다. 한글과 라틴을 섞지 않기 위해 한 패밀리로 통일한다.
    matplotlib은 없는 폰트를 조용히 대체하므로 설치 목록과 대조해 실제 이름을 돌려준다."""
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    prefs = ((_TREND_CFG["font"],) if _TREND_CFG["font"] else ()) + TREND_FONT_PREFS
    for name in prefs:
        if name in installed:
            return name
    logger.warning("추이 그래프: 한글 글리프가 있는 폰트를 찾지 못했습니다 (%s 중 설치된 것 없음). "
                   "그림의 한글이 □로 표시됩니다.", ", ".join(TREND_FONT_PREFS))
    return plt.rcParams["font.sans-serif"][0]


def apply_trend_style() -> None:
    """폰트는 rcParams로 한 번만 지정한다(요소별 지정 금지). 기동 시 1회 호출."""
    fam = _resolve_trend_font()
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [fam]
    plt.rcParams["axes.unicode_minus"] = False   # 한글 폰트에 U+2212가 없어 생기는 폴백 경고 차단
    _TREND_CFG["resolved_font"] = fam
    logger.info("Trend style: font=%s format=%s dpi=%d figsize=%s",
                fam, _TREND_CFG["format"], _TREND_CFG["dpi"], _TREND_CFG["figsize"])


def _trend_yticks(lo: float, hi: float, safe: float, warn: float, min_sep: float) -> list:
    """겹치지 않는 y눈금만 고른다. 임계값(주의/위험)이 최우선 — 화재값이 임계값의 6배라
    0~max 선형축에서는 임계선 둘이 바닥에 몰려 라벨이 서로 먹힌다.
    min_sep은 축 높이 대비 최소 간격(패널이 낮을수록 커진다)."""
    span = hi - lo
    kept: list = []
    for cand in (warn, safe, hi, lo):
        if all(abs(cand - k) / span >= min_sep for k in kept):
            kept.append(cand)
    return sorted(kept)


def _trend_time_format(stamps: list) -> str:
    """눈금 시각 형식. jsonl 재생은 5초 간격이라 HH:MM이면 15점이 전부 같은 값으로 찍힌다.
    화면에 보이는 구간이 짧으면 초까지 쓴다."""
    fmt = _TREND_CFG["time_format"]
    if fmt != "auto":
        return fmt
    span_s = (stamps[-1] - stamps[0]).total_seconds() if len(stamps) > 1 else 0.0
    return "%H:%M" if span_s >= 600 else "%H:%M:%S"


def _trend_ylim(channel: str) -> tuple:
    """채널 고정 y범위. 기본값은 게이지 스케일 최대(GAUGE_THRESHOLDS[ch]['max'])를 그대로 쓴다.
    임계값 숫자를 그리기 코드에 복제하지 않으려는 것 — 게이지와 절대 어긋날 수 없다."""
    override = _TREND_CFG["ylim"].get(channel)
    return override if override else (0.0, float(GAUGE_THRESHOLDS[channel]["max"]))


def build_trend_figure():
    """누적 버퍼로 3단 subplot. 데이터 없으면 None.
    위험도는 '세로 위치'가 전달한다 — 배경을 게이지와 같은 임계 구간(안전/주의/위험)으로 칠하고
    y범위를 고정한다. 이상 표시는 라벨(anomaly_flag)이 아니라 값이 임계선을 넘었는지로 정한다
    (_gauge_zone 재사용 -> 게이지와 판정이 어긋날 수 없다)."""
    # 락 안에서 스냅샷만 뜨고 그리기는 밖에서 한다. 길이가 어긋난 중간 상태를 절대 읽지 않도록
    # 가장 짧은 계열에 맞춰 자른다.
    with _trend_lock:
        n = min(len(_sensor_trend[k]) for k in ("label", "pm25", "pm10", "co2"))
        if n == 0:
            return None
        stamps = list(_sensor_trend["label"][-n:])
        series = {k: list(_sensor_trend[k][-n:]) for k in ("pm25", "pm10", "co2")}
    # pyplot 전역 레지스트리를 쓰지 않는다. plt.close("all")은 다른 스레드가 직렬화 중인
    # Figure까지 닫아 버리고, 안 닫으면 tick마다 Figure가 쌓인다. 맨 Figure는 GC가 가져간다.
    fig = Figure(figsize=_TREND_CFG["figsize"], dpi=_TREND_CFG["dpi"])
    # 여백은 명시값으로 고정한다. tight_layout은 이 축 구성과 호환되지 않고(경고),
    # tick마다 라벨 폭에 따라 축이 움직여 시연 중 그래프가 덜컹거린다.
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, _TREND_CFG["co2_ratio"]],
                          hspace=0.45, left=0.135, right=0.975, top=0.945, bottom=0.105)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    xs = list(range(n))

    heights = [1.0, 1.0, _TREND_CFG["co2_ratio"]]
    for ax, ch, key, hr in zip(axes, SUMMARY_CHANNELS, ("pm25", "pm10", "co2"), heights):
        th = GAUGE_THRESHOLDS[ch]
        lo, hi = _trend_ylim(ch)
        color = TREND_LINE_COLORS[ch]
        raw = series[key]
        # 축 범위를 넘는 값은 축을 다시 스케일하지 않고 선을 끝에 고정(clamp)한다.
        vals = [float("nan") if v is None else min(float(v), hi) for v in raw]

        for zone, y0, y1 in (("safe", lo, th["safe"]), ("warn", th["safe"], th["warn"]),
                             ("danger", th["warn"], hi)):
            ax.axhspan(y0, y1, color=TREND_BAND_COLORS[zone], alpha=TREND_BAND_ALPHA[zone],
                       lw=0, zorder=0)
        for edge in (th["safe"], th["warn"]):
            ax.axhline(edge, color=TREND_AXIS_COLOR, lw=0.9, ls=(0, (4, 3)), zorder=1)

        ax.plot(xs, vals, color=color, lw=2.6, zorder=3, solid_capstyle="round")
        # 위험 구간에 들어간 뒤의 선분만 위험색으로 덧그린다.
        for i in range(len(xs) - 1):
            a, b = raw[i], raw[i + 1]
            if a is None or b is None:
                continue
            if _gauge_zone(ch, a) == "danger" and _gauge_zone(ch, b) == "danger":
                ax.plot(xs[i:i + 2], vals[i:i + 2], color=TREND_BAND_COLORS["danger"],
                        lw=3.4, zorder=4, solid_capstyle="round")
        # 임계선 위 = 채운 마커, 아래 = 빈 마커. 축을 넘은 점은 위쪽 삼각형으로 별도 표시.
        for x, v, cv in zip(xs, raw, vals):
            if v is None:
                continue
            zone = _gauge_zone(ch, v)
            if zone == "safe":
                ax.plot(x, cv, marker="o", ms=6.0, mfc="white", mec=color, mew=1.7, zorder=5)
            else:
                ax.plot(x, cv, marker="o", ms=7.5, mfc=TREND_BAND_COLORS[zone], mec=color,
                        mew=1.5, zorder=5)
            if v > hi:
                ax.plot(x, hi, marker="^", ms=9.0, mfc=TREND_BAND_COLORS["danger"],
                        mec="white", mew=1.0, zorder=6, clip_on=False)

        last = next((v for v in reversed(raw) if v is not None), None)
        if last is not None:
            ax.annotate(f"{last:,.0f}", xy=(xs[-1], min(last, hi)), xytext=(7, 0),
                        textcoords="offset points", va="center", ha="left",
                        fontsize=12, fontweight="bold", color=color,
                        annotation_clip=False, zorder=7)

        ax.set_title(f"{ch} ({th['unit']})", fontsize=11, loc="left", pad=5)
        ax.set_ylim(lo, hi)
        ax.set_yticks(_trend_yticks(lo, hi, th["safe"], th["warn"], 0.075 / hr))
        ax.set_xlim(-0.4, len(xs) - 1 + max(1.6, len(xs) * 0.14))
        ax.grid(True, axis="y", color=TREND_GRID_COLOR, lw=0.7, zorder=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10, length=3, color=TREND_AXIS_COLOR)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(TREND_AXIS_COLOR)

    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    n = len(stamps)
    # 마지막 점에서 거꾸로 등간격으로 잡는다. 앞에서부터 잡고 마지막을 끼워 넣으면
    # 끝의 두 눈금이 붙어 라벨이 겹친다.
    step = max(1, (n - 1) // 4) if n > 1 else 1
    ticks = sorted(i for i in range(n - 1, -1, -step))
    axes[-1].set_xticks(ticks)
    tfmt = _trend_time_format(stamps)
    axes[-1].set_xticklabels([stamps[i].strftime(tfmt) for i in ticks])
    return fig


def _auto_init():
    global chatbot_searcher, answer_gen, _sensor_client, _social_client
    db_file = _DB_FILE["v"]
    db_path = Path(db_file)
    if db_path.exists():
        colls = [c.strip() for c in DEFAULT_COLLECTIONS.split(",")]
        chatbot_searcher = GradioSearcher(db_file=db_file, collections=colls)
        logger.info(f"Auto-init: {db_file} | {colls}")
    answer_gen = ThreeLayerAnswerGenerator(llm="openai")

    endpoint_cfg = json.loads(ENDPOINT_CONFIG.read_text(encoding="utf-8")) if ENDPOINT_CONFIG.exists() else {}
    sensor_cfg = endpoint_cfg.get("sensor")
    social_cfg = endpoint_cfg.get("social")

    if sensor_cfg:
        _sensor_client = SensorAPIClient(source="endpoint", base_url=sensor_cfg["base_url"],
                                         device_id=sensor_cfg.get("device_id", SENSOR_DEVICE),
                                         window=sensor_cfg.get("window", 60))
        logger.info(f"Sensor client: endpoint via endpoint.json ({sensor_cfg['base_url']})")
    elif SENSOR_SOURCE == "endpoint" and SENSOR_ENDPOINT:
        _sensor_client = SensorAPIClient(source="endpoint", base_url=SENSOR_ENDPOINT, device_id=SENSOR_DEVICE)
        logger.info(f"Sensor client: endpoint {SENSOR_ENDPOINT}")
    elif Path(SENSOR_JSONL).exists():
        _sensor_client = SensorAPIClient(source="jsonl", jsonl_path=SENSOR_JSONL, device_id=SENSOR_DEVICE)
        _sensor_client.seek(_sensor_client.find_anomaly_index())
        logger.info(f"Sensor client: jsonl replay {SENSOR_JSONL}")
    else:
        logger.warning(f"Sensor source unavailable (source={SENSOR_SOURCE}, jsonl={SENSOR_JSONL})")

    if _PIN_SNAPSHOT["v"]:
        # 고정 스냅샷은 endpoint 설정보다 우선한다. 아니면 --pin-snapshot이 조용히 무시된다.
        _social_client = SocialAPIClient(source="snapshot", snapshot_dir=SOCIAL_SNAPSHOT_DIR,
                                         location=SOCIAL_LOCATION, pin_filename=_PIN_SNAPSHOT["v"])
        logger.info(f"Social client: snapshot PINNED {_PIN_SNAPSHOT['v']}")
    elif social_cfg:
        _social_client = SocialAPIClient(
            source="endpoint",
            base_url=social_cfg.get("base_url", SOCIAL_ENDPOINT),
            location=social_cfg.get("location", SOCIAL_LOCATION),
            scenario_time=social_cfg.get("scenario_time"),
            save_json=social_cfg.get("save_json", False),
        )
        logger.info(f"Social client: endpoint via endpoint.json "
                    f"(location={social_cfg.get('location', SOCIAL_LOCATION)}, "
                    f"scenario_time={social_cfg.get('scenario_time')}, save_json={social_cfg.get('save_json', False)})")
    elif SOCIAL_SOURCE == "endpoint":
        _social_client = SocialAPIClient(source="endpoint", base_url=SOCIAL_ENDPOINT, location=SOCIAL_LOCATION)
        logger.info(f"Social client: endpoint {SOCIAL_ENDPOINT} (location={SOCIAL_LOCATION})")
    elif SOCIAL_SOURCE == "snapshot" and Path(SOCIAL_SNAPSHOT_DIR).is_dir():
        _social_client = SocialAPIClient(source="snapshot", snapshot_dir=SOCIAL_SNAPSHOT_DIR, location=SOCIAL_LOCATION)
        logger.info(f"Social client: snapshot replay {SOCIAL_SNAPSHOT_DIR}")
    else:
        _social_client = SocialAPIClient(source="mock", location=SOCIAL_LOCATION)
        logger.info("Social client: mock")


# ============================================================
# 시나리오 정의
# ============================================================

CHATBOT_SCENARIOS = {
    # ---- 엑셀 시나리오 (메인 데모용) ----
    "alert_excel_fire": {
        "name": "[알림형] 건물 화재 - 엑셀 시나리오",
        "mode": "alert", "user_id": "user_005", "source": "iot",
        "description": "엑셀 UX 시나리오 기반. 카페에서 친구를 기다리던 중 3층 전기실 연기 감지 알림 수신. 대피 → 진압 → 사후 설명까지.",
        "image_path": "sensor_data/fire/1.jpg",
        "bot_alert": (
            "**긴급 알림**\n\n"
            "3층 전기실에서 연기 센서가 감지되었습니다.\n"
            "- 센서 2곳 동시 감지\n"
            "- 화재 여부 확인 중\n\n"
            "환기구를 닫고 주변을 확인하세요."
        ),
        "followups": [
            "무슨 일이에요?",
            "지금 건물 안에 있는데 어떻게 해야 해요?",
            "대피해야 하나요?",
        ],
    },
    "query_excel_smoke": {
        "name": "[질의형] 연기 목격 - 엑셀 시나리오",
        "mode": "query", "user_id": "user_005", "source": "none",
        "description": "엑셀 UX 시나리오 기반. 퇴근 후 집에서 창밖 연기와 사이렌 소리를 듣고 불안해서 챗봇에 질문. 확인 → 안심 → Closure까지.",
        "image_path": "sensor_data/fire/4.jpg",
        "user_query": "근처에 화재 났어?",
        "followups": [
            "근데 연기 같은 게 보이는데...",
            "어떻게 해야 해?",
            "지금은 어때?",
        ],
    },

    # ---- 기존 시나리오 ----
    "none": {
        "name": "-- 직접 입력 --",
        "mode": "query", "user_id": "user_005",
        "source": "none", "description": "시나리오 없이 자유롭게 질문합니다.",
        "followups": ["화재 발생 시 대피 방법은?", "지진이 나면 어떻게 해야 하나요?", "소화기 사용법을 알려주세요."],
    },
    "alert_fire": {
        "name": "[알림형] 센서 재난 감지",
        "mode": "alert", "user_id": "user_005", "source": "iot",
        "description": "실시간 IoT 센서 이상을 자동 감지하여 알림을 전송합니다.",
        "image_path": "sensor_data/fire/2.jpg",
        "bot_alert": "**긴급 알림**\n\n건물 3층 전기실 온도 센서에서 이상이 감지되었습니다.\n- 온도: 68도C (정상 범위 초과)\n- CO 농도: 0.12% (위험 수준)\n\n즉각 대피가 필요할 수 있습니다. 상세 분석을 확인하시겠습니까?",
        "followups": ["네, 현재 상황과 대피 방법을 알려주세요.", "지금 몇 층에서 화재인가요?", "가장 가까운 대피소가 어디인가요?"],
    },
    "alert_social": {
        "name": "[알림형] SNS 재난 감지",
        "mode": "alert", "user_id": "user_002", "source": "social",
        "description": "소셜 모니터링에서 재난 키워드를 감지하여 알림을 전송합니다.",
        "image_path": "sensor_data/fire/3.jpg",
        "disaster_location": "경기도 시흥시 SPC삼립 시화공장",
        "disaster_coords": (37.3398, 126.7281),
        "bot_alert": "**SNS 이상 감지 알림**\n\nSNS에서 '화재', '대피', '소방대' 키워드가 급증하고 있습니다.\n- 경기도 시흥시 SPC삼립 시화공장 인근 화재 발생 가능성.\n- YouTube/Threads에서 관련 게시물 다수 감지됨.\n\n상세 상황을 확인하시겠습니까?",
        "followups": ["네, 주변 상황을 알려주세요.", "어디서 화재가 발생했나요?", "대피해야 하나요?"],
    },
    "query_fire": {
        "name": "[질의형] 화재 대피 방법",
        "mode": "query", "user_id": "user_005", "source": "none",
        "description": "사용자가 화재 상황에서 대피 방법을 직접 질의합니다.",
        "disaster_location": "서울시 강남구 역삼동",
        "disaster_coords": (37.5000, 127.0365),
        "user_query": "아파트에서 화재가 발생했습니다. 연기가 복도에 가득한데 어떻게 대피해야 하나요?",
        "followups": ["소화기는 어떻게 사용하나요?", "119에 신고할 때 뭐라고 해야 하나요?", "노약자가 있는데 어떻게 해야 하나요?"],
    },
    "query_sensor": {
        "name": "[질의형] 센서 데이터 분석",
        "mode": "query", "user_id": "user_004", "source": "iot",
        "description": "사용자가 건물 IoT 센서 상태를 직접 확인 요청합니다.",
        "disaster_location": "대구시 중구 동성로 대구백화점",
        "disaster_coords": (35.8714, 128.5956),
        "user_query": "현재 건물 IoT 센서 데이터를 보면 어떤 위험이 있나요?",
        "followups": ["대피해야 하나요?", "센서 수치가 정상으로 돌아왔나요?", "소방서에 자동 신고되나요?"],
    },
}

# 프로토콜 시나리오 7개 병합 (기존 키 유지).
CHATBOT_SCENARIOS.update(CHATBOT_SCENARIOS_ADD)

DEFAULT_FOLLOWUPS = ["화재 발생 시 대피 방법은?", "지진이 나면 어떻게 해야 하나요?", "소화기 사용법을 알려주세요."]


# ============================================================
# Helpers
# ============================================================

def _get_user_label(user_id: str) -> str:
    if user_id not in USER_PROFILES:
        return user_id
    p = USER_PROFILES[user_id]
    label = f"{p['name']} | {p['location']}"
    if p.get("nearby_shelter"):
        label += f" | 대피소: {p['nearby_shelter']}"
    return label


def _render_data_source() -> str:
    """센서 데이터 출처. 상태바(정상/이상=현재 수치 판정)와는 다른 축이라 별도 줄로 둔다.
    부팅 시 클라이언트 종류로 결정되므로 세션 중에는 바뀌지 않는다."""
    if _sensor_client is None:
        return "⚠ 센서 데이터 소스 없음"
    if _sensor_client.source == "endpoint":
        return f"🔌 실시간 센서 연결됨 · {_sensor_client.device_id or SENSOR_DEVICE}"
    return "▶ 저장 데이터 재생 중 (실시간 연결 아님)"


def _render_user_loc(user_id: str) -> str:
    """우측 패널 최상단 위치 줄. 거리 필터 비교 시 좌표가 바뀐 것이 화면에 보이게 한다.
    좌표 없는 프로필(게스트)은 반경 게이트가 성립하지 않으므로 위치를 표기하지 않는다."""
    p = USER_PROFILES.get(user_id)
    if p is None or p.get("lat") is None or p.get("lon") is None:
        return "위치 미설정"
    return f"{p['name']}님의 현재 위치 · {p['location']}"


# 배너/상태바가 공유하는 요약 채널. 이 테스트베드에서 실제로 반응하는 채널만 둔다
# (Temperature는 정상/화재 구간에서 거의 움직이지 않으므로 요약에 넣지 않는다).
SUMMARY_CHANNELS = ["PM2.5", "PM10", "CO2"]
_MISSING_TEXT = "-"

# 게이지 임계값. 라벨 jsonl에서 산출했다(normal n=10043, fire n=31).
# PM 경계는 normal 구간의 p99이자 대략 mu+3s (PM2.5 p99=10.3/mu+3s=32.9, PM10 p99=20.1/mu+3s=43.0),
# fire 구간 평균은 PM2.5 166.6 / PM10 196.4로 둘 다 긴급 구간 깊숙이 박힌다.
# CO2는 이 데이터셋에서 두 클래스를 가르지 못한다(fire 평균 644.9, normal p99 985.4) — STATUS.md 참조.
# 수정은 이 딕셔너리 한 곳에서만 한다.
GAUGE_THRESHOLDS: Dict[str, Dict[str, Any]] = {
    "PM2.5": {"safe": 10, "warn": 35, "max": 250, "unit": "㎍/㎥"},
    "PM10": {"safe": 20, "warn": 45, "max": 280, "unit": "㎍/㎥"},
    "CO2": {"safe": 800, "warn": 1000, "max": 1500, "unit": "ppm"},
}


def _gauge_value(sensor_json: Optional[Dict[str, Any]], channel: str) -> Optional[float]:
    """채널의 유효값 평균. 숫자 라인(get_sensor_summary_text)과 같은 결측 규칙을 쓴다.
    유효값이 하나도 없으면(전부 -1 등) None -> 게이지는 마커 없이 회색 트랙으로 그린다."""
    vals = (sensor_json or {}).get("data", {}).get(channel)
    if not isinstance(vals, list):
        return None
    nums = [v for v in vals
            if v is not None and v != MISSING_SENTINEL and abs(v) < 2_000_000_000]
    return sum(nums) / len(nums) if nums else None


def _gauge_zone(channel: str, value: float) -> str:
    th = GAUGE_THRESHOLDS[channel]
    if value < th["safe"]:
        return "safe"
    return "warn" if value < th["warn"] else "danger"


def _render_gauge_html(sensor_json: Optional[Dict[str, Any]] = None) -> str:
    """센서 상세 아코디언용 가로 게이지 바. matplotlib이 아니라 CSS 폭 비율로 그린다
    (tick마다 이미지를 새로 만들지 않고, 스타일은 static/app.css에서 조정 가능)."""
    rows = []
    for ch in SUMMARY_CHANNELS:
        th = GAUGE_THRESHOLDS[ch]
        mx, safe, warn = th["max"], th["safe"], th["warn"]
        # zone 폭은 임계값 비율 그대로. 눈금 라벨도 같은 폭을 써서 각 구간 아래에 놓는다.
        w_safe = 100.0 * safe / mx
        w_warn = 100.0 * (warn - safe) / mx
        w_danger = 100.0 - w_safe - w_warn
        val = _gauge_value(sensor_json, ch)
        label = html.escape(ch)
        unit = html.escape(th["unit"])

        if val is None:
            body = (f'<div class="gauge-track gauge-missing">'
                    f'<div class="gauge-zone" style="width:100%"></div></div>')
            val_txt = _MISSING_TEXT
        else:
            # 스케일 최대를 넘는 값은 트랙 끝에 고정한다(마커가 밖으로 나가지 않도록).
            pos = max(0.0, min(1.0, val / mx)) * 100.0
            zone = _gauge_zone(ch, val)
            body = (
                f'<div class="gauge-track">'
                f'<div class="gauge-zone zone-safe" style="width:{w_safe:.2f}%"></div>'
                f'<div class="gauge-zone zone-warn" style="width:{w_warn:.2f}%"></div>'
                f'<div class="gauge-zone zone-danger" style="width:{w_danger:.2f}%"></div>'
                f'<div class="gauge-marker marker-{zone}" style="left:{pos:.2f}%"></div>'
                f'</div>'
            )
            val_txt = f"{val:.1f} {unit}"

        rows.append(
            f'<div class="gauge-row">'
            f'<div class="gauge-head"><span class="gauge-label">{label}</span>'
            f'<span class="gauge-val">{html.escape(val_txt)}</span></div>'
            f'{body}'
            f'<div class="gauge-ticks">'
            f'<span style="width:{w_safe:.2f}%">안전</span>'
            f'<span style="width:{w_warn:.2f}%">위험</span>'
            f'<span style="width:{w_danger:.2f}%">긴급</span>'
            f'</div></div>'
        )
    return '<div class="gauge-wrap">' + "".join(rows) + "</div>"


def get_sensor_context(sensor_json: Dict[str, Any], channels=None) -> str:
    """센서 JSON -> 텍스트 요약. channels=None이면 전체 채널(LLM 컨텍스트용),
    channels 지정 시 해당 채널만(센서 상세 아코디언 표시용)."""
    return get_sensor_summary_text(sensor_json, channels=channels)


def build_alert_message(sensor_json: Dict[str, Any]) -> str:
    """긴급 배너: 상태만 전달한다(수치·디바이스 id·좌표 없음).
    측정값은 '센서 상세' 아코디언 한 곳에만 있다."""
    meta = sensor_json.get("metadata", {})
    if meta.get("anomaly_flag", False):
        dtype = meta.get("disaster_type", {}).get("main_tag", "이상")
        header = f"**긴급 알림**\n\n{dtype} 의심 - IoT 센서 이상이 감지되었습니다."
    else:
        header = "**센서 모니터링**\n\nIoT 센서 실시간 수신 중 - 현재 정상 범위입니다."
    return f"{header}\n\n측정값은 '센서 상세'를 열어 확인하세요."


def build_status_line(sensor_json: Optional[Dict[str, Any]]) -> str:
    """한 줄 상태바: 점 + 상태어만. 수치·단위는 넣지 않는다('센서 상세'에만)."""
    if sensor_json is None:
        return "🔌 센서 연결 대기 중"
    meta = sensor_json.get("metadata", {})
    if meta.get("anomaly_flag", False):
        dtype = meta.get("disaster_type", {}).get("main_tag", "이상")
        return f"🔴 이상 감지 ({dtype})"
    return "🟢 정상"


def build_chat_alert(sensor_json: Optional[Dict[str, Any]], recovery: bool = False) -> str:
    """채팅 전용 한 줄 알림: 상태 전환(정상↔이상) 시 말풍선으로 append.
    recovery=True: 화재→정상 전환. False: 초기 정상 표시 또는 이상 감지.
    상태 변화와 행동만 말하고 측정값은 넣지 않는다('센서 상세'에만)."""
    if sensor_json is None:
        return "🔌 센서 연결 대기 중입니다."
    meta = sensor_json.get("metadata", {})
    if meta.get("anomaly_flag", False):
        dtype = meta.get("disaster_type", {}).get("main_tag", "이상")
        label = "화재" if dtype == "fire" else dtype
        return f"🔴 {label} 감지 — 센서 상세에서 측정값을 확인하세요."
    return "🟢 정상 상태로 복귀했습니다." if recovery else "🟢 정상 상태입니다."


def _user_coords(user_id):
    p = USER_PROFILES.get(user_id or "")
    if p and p.get("lat") is not None:
        return p["lat"], p["lon"]
    return None, None


def _summarize_nearest(inc, data, lat, lon) -> str:
    dist = haversine(lat, lon, inc.get("latitude", 0), inc.get("longitude", 0))
    return (
        f"현재 위치 기준 가장 가까운 재난: {inc.get('incident_type','')} @ {inc.get('location_text','')} (약 {dist:.0f}km)\n"
        f"상황: {inc.get('summary','')}\n"
        f"신뢰도: {inc.get('confidence','')} · 출처: {inc.get('source','')}"
    )


def _nearest_news_incident(user_id: Optional[str]) -> Optional[str]:
    """_NEWS_CACHE의 실시간 기사 중 사고 지점으로 판정된 것에서 가장 가까운 건을 요약한다.
    스냅샷 incidents(고정 파일)와 달리 오늘 기사에서 나오므로 시각·매체·링크가 실재한다.
    사고 지점 판정이 없거나 좌표가 없으면 None -> 호출부가 스냅샷 경로로 넘어간다."""
    lat, lon = _user_coords(user_id)
    if lat is None:
        return None
    cands = []
    for it in _NEWS_CACHE.get("items") or []:
        if not it.get("is_incident_site") or it.get("lat") is None:
            continue
        cands.append((haversine(lat, lon, it["lat"], it["lon"]), it))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    dist, it = cands[0]
    # 반경 게이트가 켜져 있으면 밖의 화재는 '가장 가까운 재난'으로 올리지 않는다.
    # 스냅샷으로 넘어가지 않고 여기서 없다고 말한다 — 넘어가면 고정 스냅샷 사건이 되살아난다.
    radius = _INCIDENT_RADIUS_KM["v"]
    if _NEWS_CFG.get("incident_gate", "on") == "on" and dist > radius:
        return f"반경 {radius:g}km 내 화재 기사 없음 (가장 가까운 건 약 {dist:.1f}km)"
    dup = f" · 관련 보도 {it['dup_count']}건" if it.get("dup_count", 1) > 1 else ""
    # 거리만 주면 모델이 11km 화재에도 대피를 지시한다. 위험도 밴드 문구를 함께 넣는다
    # (>10km면 '직접 위험 범위 밖 — 상황 모니터링 권장').
    band = get_distance_info(lat, lon, f"서울 {it.get('district','')}",
                             disaster_coords=(it["lat"], it["lon"]))
    # 신뢰도 점수는 기사에 없다. 지어내지 않고 매체·시각으로 대체한다.
    return (
        f"현재 위치 기준 가장 가까운 재난: 화재 @ 서울 {it.get('district','')} (약 {dist:.1f}km)\n"
        f"상황: {it.get('title','')}\n"
        f"출처: {it.get('source','')} · {it.get('published_at','')}{dup}\n"
        f"{band}"
    )


def _summarize_news_headlines() -> str:
    """우측 패널에 뜬 기사의 '헤드라인만' GPT로 요약한다. 본문·요약문은 넣지 않는다.
    첫 말풍선이 수집 시각 기준 상황을 말하게 하려는 용도.
    기사가 없거나 OpenAI 클라이언트가 없으면 빈 문자열 -> 호출부가 기존 문구로 넘어간다."""
    if _NEWS_CFG.get("summary", "on") != "on":
        return ""
    items = _NEWS_CACHE.get("items") or []
    if not items or answer_gen is None or answer_gen.client is None:
        return ""
    lines = "\n".join(
        f"- {it.get('title','')} ({it.get('district') or '지역 미상'}, {it.get('published_at','')})"
        for it in items
    )
    # 헤드라인의 published_at은 MM-DD라 연도가 없다. 기준 시각을 주지 않으면 모델이 연도를 지어낸다.
    # 서버 로캘은 UTC다. published_at이 KST 기준이므로 여기서도 KST로 맞춰야 9시간이 어긋나지 않는다.
    now_kst = datetime.now(news_client.KST).strftime("%Y년 %m월 %d일 %H:%M")
    prompt = (
        f"현재 시각은 {now_kst}(KST)이다.\n"
        "아래는 방금 수집한 서울 화재 관련 뉴스 헤드라인 목록이다. 헤드라인에 적힌 내용만 사용해\n"
        "지금 상황을 한국어 2~3문장으로 요약하라.\n"
        "- 헤드라인에 없는 원인·피해·진행 상황을 추측해 덧붙이지 말 것\n"
        "- 연도는 위에 주어진 현재 시각을 따를 것. 임의로 추정하지 말 것\n"
        "- 같은 사건이 여러 건이면 하나로 묶어 말할 것\n"
        "- 발생 지역과 시각을 포함할 것\n"
        "- 대피 여부를 단정하지 말 것\n\n"
        f"{lines}"
    )
    resp = answer_gen.client.chat.completions.create(
        model=answer_gen.model,
        messages=[{"role": "user", "content": prompt}],
    )
    return (resp.choices[0].message.content or "").strip()


def _news_opening_block(user_id: Optional[str]) -> str:
    """첫 말풍선의 기사 블록. SNS는 더 이상 쓰지 않으므로 라벨에서도 뺀다.
    요약(서울 전역 기사)과 재난 문구(내 위치 기준 최근접)는 성격이 달라 둘 다 낸다.
    요약이 성공하면 재난 문구를 건너뛰던 예전 구조에서는 5km 게이트 결과가 보이지 않았다."""
    parts = []
    summary = _summarize_news_headlines()
    if summary:
        parts.append(f"**실시간 기사 요약**\n\n{summary}")
    ctx = get_social_context(user_id)
    if ctx:
        parts.append(f"**주변 재난 정보**\n\n{ctx}")
    return "\n\n".join(parts)


def _incidents_within(incidents, lat, lon, radius_km: float) -> List[Dict[str, Any]]:
    """사용자 좌표 기준 radius_km 이내 incident만 거리순으로. 좌표 없는 항목은 제외."""
    near = []
    for inc in incidents:
        ilat, ilon = inc.get("latitude"), inc.get("longitude")
        if ilat is None or ilon is None:
            continue
        dist = haversine(lat, lon, ilat, ilon)
        if dist <= radius_km:
            near.append((dist, inc))
    near.sort(key=lambda x: x[0])
    return [inc for _, inc in near]


def get_social_context(user_id: Optional[str] = None) -> str:
    """사용자 위치(USER_PROFILES) 기준 반경 내 사건 1건을 중심으로 컨텍스트 구성.
    한 대화 내에서는 캐시로 같은 사건 유지(시연 일관성), '대화 초기화' 시 캐시를 비워 다음 데이터로.
    반경(_INCIDENT_RADIUS_KM) 밖 사건으로 폴백하지 않는다 — 없으면 없다고 말한다.
    좌표 없는 사용자(guest)는 거리 게이트를 적용할 수 없으므로 같은 empty state에 사유를 덧붙인다."""
    # 실시간 기사에서 사고 지점이 잡히면 그쪽을 먼저 쓴다. 스냅샷 incidents는 고정 파일이라
    # 화면의 '가장 가까운 재난'이 몇 달 전 데이터로 굳어버린다.
    if _NEWS_CFG.get("incident_source", "news") == "news":
        news_ctx = _nearest_news_incident(user_id)
        if news_ctx:
            return news_ctx
    if _social_client is None:
        return ""
    if _social_cache.get("data") is None:
        data = _social_client.get_social_data()
        if data is None:
            return "⚠ 실시간 SNS 서버(/collect/run)에 연결할 수 없습니다. 시연 시 SNS 서버를 먼저 기동해 주세요."
        _social_cache["data"] = data
    data = _social_cache["data"]
    lat, lon = _user_coords(user_id)
    radius = _INCIDENT_RADIUS_KM["v"]
    if lat is None:
        return f"반경 {radius:g}km 내 재난 정보 없음 (위치 미설정)"
    near = _incidents_within(data.get("incidents", []), lat, lon, radius)
    if not near:
        return f"반경 {radius:g}km 내 재난 정보 없음"
    return _summarize_nearest(near[0], data, lat, lon)


def _ns_title_html(item: Dict[str, Any]) -> str:
    """제목: url 있으면 새 탭 링크, 없으면 굵은 텍스트. 스냅샷 텍스트는 신뢰 불가 → 전부 escape."""
    title = html.escape(item.get("title", "") or "")
    url = item.get("url", "") or ""
    if url:
        return f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener">{title}</a>'
    return f'<b>{title}</b>'


def _ns_item_html(item: Dict[str, Any], meta_keys, source_label: str = "") -> str:
    """source_label을 meta 줄 맨 앞에 붙여 채널명이 발행처로 오인되지 않게 한다."""
    parts = [html.escape(source_label)] if source_label else []
    parts += [html.escape(item.get(k, "") or "") for k in meta_keys if item.get(k)]
    meta = " · ".join(parts)
    meta_html = f'<span class="ns-meta"> · {meta}</span>' if meta else ""
    summary = html.escape(item.get("summary", "") or "")
    body = f'<div class="ns-body">{summary}</div>' if summary else ""
    return f'<details class="ns-item"><summary>{_ns_title_html(item)}{meta_html}</summary>{body}</details>'


def _fetch_news_items() -> List[Dict[str, Any]]:
    """_NEWS_CFG 설정으로 실시간 수집한다."""
    return news_client.fetch_news(
        location=_NEWS_CFG["location"], keyword=_NEWS_CFG["keyword"],
        display=_NEWS_CFG["display"], sort=_NEWS_CFG["sort"],
        max_age_hours=_NEWS_CFG["max_age_hours"], max_items=_NEWS_CFG["max_items"],
        dup_window_hours=_NEWS_CFG["dup_window_hours"],
    )


def _refresh_news_cache() -> None:
    """_NEWS_CACHE를 채운다. off=비움, fixture=파일, api=실시간만, auto=실시간 후 실패/0건이면 fixture.
    auto의 폴백은 조용히 넘어가지 않는다 — fallback 사유를 남겨 패널에 표시한다."""
    source = _NEWS_CFG.get("source", "off")
    if source == "off":
        _NEWS_CACHE.update({"items": [], "error": "", "fallback": ""})
        return
    if source == "fixture":
        _NEWS_CACHE.update({"items": news_client.load_fixture(_NEWS_CFG["fixture"]),
                            "error": "", "fallback": ""})
        return
    if source == "auto":
        # 실시간을 먼저 시도한다. 수집 실패(NewsApiError)나 0건이면 저장본으로 대체하고 사유를 남긴다.
        try:
            items = _fetch_news_items()
        except news_client.NewsApiError as e:
            items, reason = [], f"실시간 수집 실패({e})"
        else:
            reason = "" if items else "실시간 수집 0건"
        if items:
            _NEWS_CACHE.update({"items": items, "error": "", "fallback": ""})
        else:
            _NEWS_CACHE.update({"items": news_client.load_fixture(_NEWS_CFG["fixture"]),
                                "error": "", "fallback": reason})
        return
    _NEWS_CACHE.update({"items": _fetch_news_items(), "error": "", "fallback": ""})


def _news_display_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """기사 항목에 표시용 거리·중복 문구를 덧붙인다.
    거리는 사고 지점으로 판정된 기사에만 붙는다 — 라벨뿐인 구(요약에서만 잡힌 협약 장소 등)에
    거리를 붙이면 그 구에서 불이 난 것처럼 읽힌다.
    --news-radius-km는 거르지도 숨기지도 않고 '근접' 표시만 고른다. 서울이 동서로 ~30km라
    어떤 반경을 잡아도 사용자 위치에 따라 대부분의 기사에서 거리가 비어버리기 때문이다."""
    extra = {}
    if item.get("dup_count", 1) > 1:
        extra["dup_text"] = f"외 {item['dup_count'] - 1}건"
    if not item.get("is_incident_site"):
        return {**item, **extra} if extra else item
    lat, lon = item.get("lat"), item.get("lon")
    u_lat, u_lon = _user_coords(_ACTIVE_USER["v"])
    if lat is None or lon is None or u_lat is None:
        return {**item, **extra} if extra else item
    km = haversine(u_lat, u_lon, lat, lon)
    near = "근접 " if km <= _NEWS_RADIUS_KM["v"] else ""
    extra["distance_text"] = f"{near}약 {km:.1f}km"
    return {**item, **extra}


def _render_news_sns_html() -> str:
    """앱이 이번 턴에 이미 가져온 social payload(_social_cache)의 reports.news/sns를 파싱해 패널 HTML 생성.
    새 fetch/timer 없음. 스냅샷 모드면 현재 스냅샷의 reports. 항목 각 최대 5개. 빈 목록은 한국어 empty state.
    --panel-sections로 선택된 섹션만 렌더하고, 꺼진 섹션은 헤더·본문을 통째로 생략한다."""
    sections = _PANEL_SECTIONS["v"]
    if not sections:
        return ""                      # 둘 다 꺼짐 → 아무것도 렌더하지 않음(아코디언은 빈 채로)
    data = _social_cache.get("data")
    reports = data.get("reports", {}) if isinstance(data, dict) else {}
    blocks = []
    # 표시 순서는 플래그 입력 순서와 무관하게 기사 → SNS 로 고정한다.
    if "news" in sections:
        # 기사 항목은 스냅샷 reports.news가 아니라 Naver 수집기(_NEWS_CACHE)에서 온다.
        # 오류 문구가 있으면 "기사 없음"과 구분되도록 그 문구를 그대로 보여준다.
        news = _NEWS_CACHE.get("items") or []
        news_error = _NEWS_CACHE.get("error") or ""
        if news_error:
            body = f'<div class="ns-empty">{html.escape(news_error)}</div>'
        else:
            body = ("".join(_ns_item_html(_news_display_item(x),
                                          ("source", "published_at", "district", "distance_text", "dup_text"))
                            for x in news)
                    if news else '<div class="ns-empty">수집된 기사가 없습니다</div>')
            # auto 모드에서 저장본으로 대체됐으면 화면에 밝힌다(실시간과 구분되지 않으면 안 된다).
            fallback = _NEWS_CACHE.get("fallback") or ""
            if fallback:
                body = (f'<div class="ns-fallback">저장본 표시 중 · {html.escape(fallback)}</div>'
                        + body)
        blocks.append(f'<div class="ns-section"><h4 class="ns-h">기사</h4>{body}</div>')
    if "sns" in sections:
        sns = parse_sns(reports.get("sns") or "", 5)
        body = ("".join(_ns_item_html(x, ("channel", "date"), source_label="YouTube") for x in sns)
                if sns else '<div class="ns-empty">수집된 SNS 게시물이 없습니다</div>')
        blocks.append(f'<div class="ns-section"><h4 class="ns-h">SNS · YouTube</h4>{body}</div>')
    return f'<div class="ns-panel">{"".join(blocks)}</div>'


def _collect_realtime(source: str, query: str, user_id: Optional[str] = None) -> str:
    if source == "iot":
        if _sensor_client is None:
            return ""
        sensor_data = _sensor_client.get_sensor_data()
        if sensor_data is None:
            return "⚠ 실시간 센서 서버(/sensor/latest)에 연결할 수 없습니다. 시연 시 IoT 서버를 먼저 기동해 주세요."
        _last_sensor["data"] = sensor_data
        return "[센서]\n" + get_sensor_context(sensor_data)
    if source == "social":
        social_ctx = get_social_context(user_id)
        return "[SNS/재난]\n" + social_ctx if social_ctx else ""
    if source == "realtime":
        ctx = gather_realtime_context(query=query, include_news=True, include_disaster=True, include_social=True)
        return format_realtime_context_for_prompt(ctx)
    if source == "both":
        parts = []
        if _sensor_client is not None:
            sensor_data = _sensor_client.get_sensor_data()
            if sensor_data is None:
                parts.append("⚠ 실시간 센서 서버(/sensor/latest)에 연결할 수 없습니다.")
            else:
                _last_sensor["data"] = sensor_data
                parts.append("[센서]\n" + get_sensor_context(sensor_data))
        social_ctx = get_social_context(user_id)
        if social_ctx:
            parts.append("[SNS/재난]\n" + social_ctx)
        return "\n\n".join(parts)
    return ""


def _build_distance_context(user_id: str, scenario_key: str) -> str:
    profile = USER_PROFILES.get(user_id, {})
    user_lat = profile.get("lat")
    user_lon = profile.get("lon")
    scenario = CHATBOT_SCENARIOS.get(scenario_key, {})
    disaster_loc = scenario.get("disaster_location", "")
    disaster_coords = scenario.get("disaster_coords")
    if not disaster_loc:
        return ""
    return get_distance_info(user_lat, user_lon, disaster_loc, disaster_coords)


def _check_system_events(scenario_key: str, fired_events: list) -> List[int]:
    """대화 시작 이후 경과 시간(초)으로 아직 발동하지 않은 이벤트 인덱스들을 반환.
    respond(사용자 턴)와 poll tick(idle) 양쪽에서 사용한다."""
    events = SYSTEM_EVENTS.get(scenario_key, [])
    start = _chat_start_time["t"]
    if start is None:
        return []
    elapsed = (datetime.now() - start).total_seconds()
    scale = _EVENT_SCALE["v"]
    return [i for i, evt in enumerate(events)
            if i not in fired_events and elapsed >= evt["trigger_after_seconds"] * scale]


def _fire_due_events(scenario_key: str, history: list, fired_events: list):
    """경과 시간 기준 due 이벤트를 발동. message가 있으면 채팅 버블 append, None이면 append하지 않음.
    update_situation은 fired_events(인덱스) 유지로 지속되어 이후 respond가 반영한다.
    멱등(세션당 인덱스 1회). respond()와 poll tick이 공유한다. 반환: (history, fired_events)."""
    newly = _check_system_events(scenario_key, fired_events)
    if not newly:
        return history, fired_events
    fired_events = fired_events + newly
    events = SYSTEM_EVENTS.get(scenario_key, [])
    now_short = datetime.now().strftime("%H:%M")
    for i in newly:
        m = events[i].get("message")
        if m is not None:
            history = history + [{"role": "assistant", "content": m.format(current_time_short=now_short)}]
    return history, fired_events


def _get_extra_situation(scenario_key: str, fired_events: list) -> str:
    events = SYSTEM_EVENTS.get(scenario_key, [])
    parts = []
    for i in fired_events:
        if i < len(events):
            parts.append(events[i]["update_situation"])
    return "\n".join(parts)


def _get_alert_context(scenario_key: str) -> str:
    scenario = CHATBOT_SCENARIOS.get(scenario_key, {})
    if scenario.get("mode") == "alert":
        return scenario.get("bot_alert", "")
    return ""


# ============================================================
# 답변 생성
# ============================================================

def _generate_answer(query: str, mode: str, user_id: str, data_source: str,
                     use_realtime: bool, scenario_key: str,
                     llm_choice: str, history: list,
                     fired_events: list, image_path: Optional[str] = None) -> str:
    # 시나리오 기본 이미지로 채우기 전에 판정한다. 이후 image_path만으로는 사용자 사진과 구분할 수 없다.
    user_uploaded = image_path is not None
    user_info = get_user_context(user_id)
    distance_ctx = _build_distance_context(user_id, scenario_key)
    if distance_ctx:
        user_info = f"{user_info}\n\n{distance_ctx}"

    if image_path is None:
        rel = CHATBOT_SCENARIOS.get(scenario_key, {}).get("image_path")
        image_path = str(PROJECT_DIR / rel) if rel else None

    rt_prompt = ""
    if use_realtime and data_source != "none":
        rt_prompt = _collect_realtime(data_source, query, user_id)

    situation_hint = _get_alert_context(scenario_key)
    if not situation_hint:
        situation_hint = next((content_to_text(m.get("content")) for m in history if m.get("role") == "user"), "")
    search_query = f"{query} {situation_hint[:200]}".strip() if situation_hint else query

    rag_results = []
    if chatbot_searcher is not None:
        rag_results = chatbot_searcher.search_by_text(search_query, top_k=5)
        if image_path and Path(image_path).exists():
            rag_results = rag_results + chatbot_searcher.search_by_image(image_path, top_k=3)

    sensor_state_note = ""
    if data_source == "iot":
        _sd = _last_sensor.get("data")
        if _sd is not None and not _sd.get("metadata", {}).get("anomaly_flag", False):
            if user_uploaded:
                # 사용자가 직접 이미지를 올린 경우: 센서 정상 상태를 참고 정보로만 제공,
                # 이미지 내용도 함께 분석하여 통합 답변 생성
                sensor_state_note = (
                    "## 참고: 현재 IoT 센서 상태 — 정상\n"
                    "실시간 IoT 센서 측정값은 현재 정상 범위입니다. "
                    "단, 사용자가 제출한 이미지도 함께 분석하여 통합적으로 답변하세요. "
                    "센서 상태와 이미지에서 관찰되는 내용을 모두 언급하세요. "
                    "예: '현재 센서는 정상이지만, 제공해 주신 사진에서는 ...가 보입니다.'"
                )
            else:
                # 시나리오 기본 이미지만 있는 경우: 시나리오 템플릿 수치를 강하게 무효화
                sensor_state_note = (
                    "## ⚠️ 실측 센서 상태 업데이트: 정상 (위 시나리오 상황 무효화)\n"
                    "방금 조회한 IoT 센서 실측값은 **모두 정상 범위**입니다. "
                    "위 '현재 상황'에 적힌 온도·CO 수치(68°C, 0.12% 등)는 시나리오 템플릿이며 "
                    "실제 센서 데이터와 다릅니다. **실측이 정상이므로 위 수치를 인용하지 마세요.**\n\n"
                    "답변 규칙:\n"
                    "- 화재·대피를 단정하지 말 것\n"
                    "- '현재 센서는 정상 범위입니다'로 시작할 것\n"
                    "- 온도·CO 등 구체 수치는 아래 '실시간 센서 데이터'에서만 인용할 것\n"
                    "- 정상 모니터링 상태로 안내하고, 이상 발생 시 즉시 알림이 간다고 안내할 것"
                )

    extra_situation = _get_extra_situation(scenario_key, fired_events)
    if sensor_state_note:
        extra_situation = f"{sensor_state_note}\n\n{extra_situation}".strip()

    if llm_choice == "Llamion" and answer_gen is not None:
        return answer_gen.generate_threelayer_llamion(
            query=query, rag_results=rag_results, mode=mode,
            user_info=user_info, realtime_context=rt_prompt,
            image_path=image_path,
            history=history, scenario_key=scenario_key,
            extra_situation=extra_situation,
        )

    if answer_gen is not None and answer_gen.client is not None:
        return answer_gen.generate_threelayer(
            query=query, rag_results=rag_results, mode=mode,
            user_info=user_info, realtime_context=rt_prompt,
            history=history, scenario_key=scenario_key,
            extra_situation=extra_situation,
            image_path=image_path,
            user_uploaded=user_uploaded,
        )

    return _mock_stepwise_answer(query, mode, user_info)


def respond(message: str, history: list, mode: str, user_id: str,
            data_source: str, use_realtime: bool, scenario_key: str,
            llm_choice: str, fired_events: list, image_path: Optional[str] = None):
    if not message.strip():
        return history, fired_events

    if image_path and Path(image_path).exists():
        # 이미지+텍스트를 list content로 묶어 하나의 사용자 버블에 표시
        user_content = [{"path": str(Path(image_path).resolve())}, message]
    else:
        user_content = message
    history = history + [{"role": "user", "content": user_content}]

    # 시간 기반 시스템 이벤트를 먼저 반영(update_situation)한 뒤 답변을 생성해,
    # 재질의 턴의 답변이 달라진 상황을 반영하도록 한다. (poll tick과 동일한 공유 함수 사용)
    history, fired_events = _fire_due_events(scenario_key, history, fired_events)

    bot_msg = _generate_answer(
        message, mode, user_id, data_source, use_realtime,
        scenario_key, llm_choice, history, fired_events, image_path,
    )
    history = history + [{"role": "assistant", "content": bot_msg}]

    return history, fired_events


def _banner_acc_updates(sensor_json: Optional[Dict[str, Any]]):
    """현재 reading의 anomaly 여부로 alert_banner(표시/숨김)와 센서 상세 아코디언 헤더 색(elem_classes)을 갱신.
    별도 상태를 소유하지 않고 reading의 anomaly_flag만 반영한다(단일 소스 = _last_anomaly_state 전환 로직 그대로)."""
    if sensor_json is None:
        return gr.update(), gr.update()
    if sensor_json.get("metadata", {}).get("anomaly_flag", False):
        return (gr.update(value=build_alert_message(sensor_json), visible=True),
                gr.update(elem_classes=["sensor-acc", "alert-active"]))
    return (gr.update(value="", visible=False),
            gr.update(elem_classes=["sensor-acc"]))


def poll_sensor(last_event_id: Optional[str], history: list, enabled: bool = True,
                scenario_key: str = "none", fired_events: Optional[list] = None,
                chat_active: bool = True):
    """gr.Timer 콜백: 시간 기반 시나리오 이벤트 발동 + 주기적 pull(anomaly 전환) 채팅 알림.
    Timer는 항상 active; 체크박스(enabled)로 센서 채팅 append를 게이팅.
    상태바/상세/추이/배너는 enabled 무관하게 매 tick 갱신.
    시간 기반 시스템 이벤트는 사용자 입력 없이도(idle) 매 tick 발동한다(알림형 T+ 업데이트, enabled 무관).
    반환: (history, last_event_id, status, detail, gauge, trend_figure, alert_banner, sensor_acc, fired_events).

    PULL 채팅 append는 normal→anomaly 전환 시에만 한다(_last_anomaly_state 기반). 매 tick 알리면
    같은 내용이 반복된다. PUSH는 _last_anomaly_state와 무관하게 독립 동작하고 last_event_id를 그대로 돌려준다.
    append할 것이 없으면 chatbot 슬롯에 gr.update()(=변경 없음)를 반환한다. history를 그대로 돌려주면,
    대화 시작 직전에 출발한 tick이 on_start의 새 history를 덮어써 이전 시나리오의 말풍선이 되살아난다.
    설정 화면에 있는 동안(chat_active=False)은 아예 건드리지 않는다."""
    if fired_events is None:
        fired_events = []
    if _sensor_client is None or history is None:
        return (gr.update(), last_event_id, gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), fired_events)

    # 시간 기반 시나리오 이벤트: 사용자 입력 없이도 매 tick 발동(멱등). message가 있으면 채팅에 append,
    # None이면 update_situation만 적용(질의형은 시스템이 먼저 말하지 않음). respond와 동일한 공유 함수.
    # 설정 화면에서는 이전 세션 history에 이벤트를 붙이지 않는다(다음 대화로 새어 나감).
    n_before = len(history)
    if chat_active:
        history, fired_events = _fire_due_events(scenario_key, history, fired_events)
    # append가 없으면 chatbot을 건드리지 않는다.
    hist_out = history if len(history) != n_before else gr.update()

    # PUSH 우선: 센서팀이 보낸 긴급 데이터를 소비한다 (_last_anomaly_state와 독립).
    pushed = _pushed_alert.get("data")
    if pushed is not None:
        _pushed_alert["data"] = None
        status = build_status_line(pushed)
        detail = get_sensor_context(pushed, channels=SUMMARY_CHANNELS)
        gauge = _render_gauge_html(pushed)
        _trend_push(pushed)
        fig = build_trend_figure()
        fig_out = fig if fig is not None else gr.update()
        banner, acc = _banner_acc_updates(pushed)
        if enabled and chat_active and pushed.get("metadata", {}).get("anomaly_flag"):
            msg = "🚨 [PUSH] " + build_chat_alert(pushed)
            return (history + [{"role": "assistant", "content": msg}], last_event_id, status,
                    detail, gauge, fig_out, banner, acc, fired_events)
        return hist_out, last_event_id, status, detail, gauge, fig_out, banner, acc, fired_events

    # PULL: 상태 변화(전환) 시에만 채팅 append — 양방향(normal→anomaly, anomaly→normal).
    s = _sensor_client.get_sensor_data()
    status = build_status_line(s)
    detail = get_sensor_context(s, channels=SUMMARY_CHANNELS) if s is not None else "(센서 데이터 없음)"
    gauge = _render_gauge_html(s)
    _trend_push(s)
    fig = build_trend_figure()
    fig_out = fig if fig is not None else gr.update()
    banner, acc = _banner_acc_updates(s)
    if not enabled or s is None:
        return hist_out, last_event_id, status, detail, gauge, fig_out, banner, acc, fired_events

    now = bool(s.get("metadata", {}).get("anomaly_flag", False))
    was = _last_anomaly_state["anomaly"]
    _last_anomaly_state["anomaly"] = now
    if now != was and chat_active:
        msg = build_chat_alert(s, recovery=(was and not now))
        return (history + [{"role": "assistant", "content": msg}], s.get("event_id"), status,
                detail, gauge, fig_out, banner, acc, fired_events)
    return hist_out, last_event_id, status, detail, gauge, fig_out, banner, acc, fired_events


def poll_news():
    """gr.Timer 콜백: 기사 패널만 갱신한다. SNS 타이머와 분리한 이유는 수집 시간이
    두 자릿수 배로 다르기 때문이다(SNS 엔드포인트 15~60초, 뉴스 1초 미만).
    렌더 결과 해시가 직전과 같으면 gr.skip()을 돌려준다 — 다시 그리면 사용자가 펼쳐 둔
    <details>가 접히는데, 대부분의 tick은 내용이 그대로다."""
    source = _NEWS_CFG.get("source")
    if source == "auto":
        # auto의 실패 처리(=fixture 대체 + 사유 표시)는 _refresh_news_cache 안에 있다.
        _refresh_news_cache()
    elif source == "api":
        # NewsApiError만 잡는다. 수집 실패를 Gradio 트레이스백이 아니라 패널의 한국어 문구로
        # 보이게 하려는 것이고, fixture로 대체하거나 재시도하지 않는다. 다른 예외는 그대로 올라간다.
        # 이 경로에서 NewsApiError를 던지는 것은 fetch_news뿐이다(load_fixture는 ValueError).
        try:
            _refresh_news_cache()
        except news_client.NewsApiError as e:
            # api 모드는 대체하지 않는다. 폴백 표시가 남아 있으면 안 되므로 함께 비운다.
            _NEWS_CACHE.update({"items": [], "error": f"기사 수집 실패: {e}", "fallback": ""})
    rendered = _render_news_sns_html()
    digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    if digest == _NEWS_CACHE.get("digest"):
        return gr.skip()
    _NEWS_CACHE["digest"] = digest
    return rendered


def poll_social(enabled: bool = True):
    """gr.Timer 콜백: 백그라운드로 /collect/run 호출해 캐시만 갱신 (알림 push 아님).
    Timer는 항상 active이며, 체크박스(enabled) 값으로 동작 여부를 게이팅한다."""
    if not enabled:
        return
    if _social_client is None:
        return
    data = _social_client.get_social_data()
    if data is not None:
        _social_cache["data"] = data


def _mm_empty() -> Dict[str, Any]:
    """MultimodalTextbox 빈 값."""
    return {"text": "", "files": []}


def _mm_parts(mm) -> tuple:
    """MultimodalTextbox 값 -> (text, image_path|None). files[0]을 image_path로 넘긴다."""
    if not isinstance(mm, dict):
        return (mm or "").strip(), None
    files = mm.get("files") or []
    path = None
    if files:
        f = files[0]
        path = f if isinstance(f, str) else (getattr(f, "path", None) or getattr(f, "name", None))
    return (mm.get("text") or "").strip(), path


def _reset_chat():
    """대화 초기화: 화면 비우기 + SNS 캐시 비움(snapshot이면 다음 호출에서 다음 파일)."""
    _social_cache["data"] = None
    _chat_start_time["t"] = None
    return [], _mm_empty(), [], None


# ============================================================
# Gradio UI
# ============================================================

_SETUP_SCENARIO_KEYS = ("alert_excel_fire", "query_excel_smoke", "alert_fire", "alert_social", "none",
                        "q_smoke_misid", "q_nearby_fire", "q_situation_change", "q_report_delay",
                        "a_lab_fire", "a_route_blocked", "a_outside_watch")
_SOURCE_TOKENS = ("iot", "social")


def _sources_to_source(sources) -> str:
    """CheckboxGroup 선택 리스트를 기존 source 문자열로 변환.
    둘 다 -> both, iot만 -> iot, social만 -> social, 없음 -> none. (_collect_realtime는 이 4값을 이미 이해)"""
    has_iot = "iot" in sources
    has_social = "social" in sources
    if has_iot and has_social:
        return "both"
    if has_iot:
        return "iot"
    if has_social:
        return "social"
    return "none"


def create_interface(scenario: str = "alert_excel_fire", sources=("iot", "social"), user: str = "",
                     show_followups: bool = False):
    if scenario not in _SETUP_SCENARIO_KEYS:
        raise ValueError(f"알 수 없는 시나리오: {scenario} (가능: {list(_SETUP_SCENARIO_KEYS)})")
    bad = [t for t in sources if t not in _SOURCE_TOKENS]
    if bad:
        raise ValueError(f"알 수 없는 데이터 소스: {bad} (가능: {list(_SOURCE_TOKENS)})")
    if user and user not in USER_PROFILES:
        raise ValueError(f"알 수 없는 사용자: {user} (가능: {list(USER_PROFILES)})")
    _llamion_ok = Path(DEFAULT_LORA_DIR).is_dir() and Path(DEFAULT_PROJ_PATH).exists()
    gpt_ok = bool(secrets_loader.get("openai_api_key"))

    # CSS는 static/app.css에서 mount_gradio_app(css_paths=...)로 전달한다.
    # Gradio 6.6.0의 gr.Blocks(css=...)는 무시되어 브라우저에 도달하지 않는다.
    with gr.Blocks(title="재난 대응 RAG 챗봇") as demo:

        mode_state = gr.State("query")
        user_state = gr.State("user_005")
        source_state = gr.State("none")
        rt_state = gr.State(False)
        scenario_state = gr.State("none")
        llm_state = gr.State("GPT")
        fired_events_state = gr.State([])
        last_event_state = gr.State(None)
        # 채팅 화면이 떠 있는 동안만 Timer가 chatbot에 쓰도록 하는 게이트.
        chat_active_state = gr.State(False)

        # ============================
        # Screen 1: 설정 로비
        # ============================
        with gr.Column(visible=True) as setup_screen:
            gr.Markdown(
                "# 재난 대응 RAG 챗봇\n"
                "Fact - Meaning - Action 단계별 답변 시스템\n\n"
                "설정을 선택한 후 **대화 시작**을 누르세요."
            )

            # 시나리오/사용자 선택은 운영자용 실험 재현 컨트롤 → 접힌 아코디언으로 이동.
            with gr.Accordion("실험 설정", open=False):
                gr.Markdown("### 시나리오")
                scenario_dd = gr.Dropdown(
                    choices=[(CHATBOT_SCENARIOS[k]["name"], k) for k in _SETUP_SCENARIO_KEYS],
                    value=scenario, label="시나리오",
                )
                scenario_desc = gr.Markdown(CHATBOT_SCENARIOS[scenario]["description"])

                gr.Markdown("### 사용자")
                user_dd = gr.Dropdown(
                    choices=[(_get_user_label(uid), uid) for uid in USER_PROFILES],
                    value=user or "user_005", label="사용자 프로필",
                )

                gr.Markdown("### 데이터 소스")
                source_cbg = gr.CheckboxGroup(
                    choices=[("센서", "iot"), ("SNS", "social")],
                    value=list(sources), label="데이터 소스",
                )

            gr.Markdown("### LLM 엔진")
            llm_radio = gr.Radio(
                ["GPT", "Llamion"], value="GPT", label="LLM",
                info=f"GPT: {'OK' if gpt_ok else 'N/A (키 없음)'} | Llamion: {'OK' if _llamion_ok else 'N/A'}",
            )

            start_btn = gr.Button("대화 시작", variant="primary", elem_classes=["start-btn", "btn-lg"])

        # ============================
        # Screen 2: 채팅
        # ============================
        with gr.Column(visible=False) as chat_screen:
            with gr.Row():
                chat_title = gr.Markdown("## 재난 대응 챗봇")
                # btn-lg(1.5em) 제외 + min_width 최소화. 실제 폭 제한은 static/app.css #back-btn.
                back_btn = gr.Button("← 설정으로", size="sm", scale=0, min_width=0, elem_id="back-btn")

            with gr.Row(equal_height=False):
                # ---- 좌: 채팅 영역 (scale=3) ----
                with gr.Column(scale=3):
                    # buttons=[]: share/copy/copy_all 모두 끔 (메시지별 복사 아이콘 포함).
                    chatbot = gr.Chatbot(label="대화", height=720, render_markdown=True,
                                        elem_id="chatbox", group_consecutive_messages=False,
                                        buttons=[])

                    # 후속 질문(샘플 대화) 제안: 기본 숨김. --show-followups로만 노출한다.
                    # 컴포넌트는 항상 생성해 두고 visible로만 가린다(콜백 배선을 조건부로 만들지 않기 위해).
                    with gr.Column(elem_id="followups", visible=show_followups):
                        gr.Markdown("후속 질문", elem_classes=["fup-label"])
                        fup_btn1 = gr.Button(DEFAULT_FOLLOWUPS[0], size="sm", variant="secondary")
                        fup_btn2 = gr.Button(DEFAULT_FOLLOWUPS[1], size="sm", variant="secondary")
                        fup_btn3 = gr.Button(DEFAULT_FOLLOWUPS[2], size="sm", variant="secondary")

                    user_input = gr.MultimodalTextbox(
                        file_types=["image"], file_count="single",
                        placeholder="메시지를 입력하세요...", show_label=False,
                        autofocus=True, elem_id="chat-input",
                    )

                    # 체크박스와 버튼이 같은 크기로 보이도록 한 행에 elem_id를 주고 CSS에서 함께 지정한다.
                    with gr.Row(elem_id="chat-controls"):
                        live_toggle = gr.Checkbox(
                            label=f"실시간 센서 polling ({POLL_INTERVAL}초 주기)", value=True, scale=1,
                        )
                        social_toggle = gr.Checkbox(
                            label=f"SNS 실시간 수집 ({SOCIAL_POLL_INTERVAL // 60}분 주기)", value=True, scale=1,
                        )
                        clear_btn = gr.Button("대화 초기화", size="sm", scale=0, min_width=0)

                # ---- 우: 센서 패널 ----
                with gr.Column(scale=1):
                    # 현재 사용자 위치: 알림이 아니라 문맥. on_start에서만 갱신(폴링 틱과 무관).
                    user_loc = gr.Markdown(_render_user_loc(user or "user_005"), elem_id="user_loc")
                    # 긴급 배너: 이상 상태에서만 노출. 평상시 숨김.
                    alert_banner = gr.Markdown(visible=False, elem_id="alert_banner")
                    # 상태바: 항상 노출(아코디언 밖).
                    status_bar = gr.Markdown("⚪ 센서 상태 대기 중", elem_id="status_bar")
                    # 데이터 출처: 아코디언을 열지 않아도 보이도록 상태바 바로 아래.
                    data_source = gr.Markdown(_render_data_source(), elem_id="data_source")
                    # 상세/추이는 접힌 아코디언 뒤. 이상 시 헤더가 빨갛게(elem_classes swap + CSS).
                    with gr.Accordion("센서 상세", open=False, elem_classes=["sensor-acc"]) as sensor_acc:
                        sensor_detail = gr.Markdown("(센서 데이터 대기 중)", elem_id="sensor_detail")
                        # 숫자 라인을 대체하지 않고 보완한다. 첫 tick에서 채워진다.
                        gauge_html = gr.HTML(_render_gauge_html(), elem_id="gauge_panel")
                        sensor_trend_plot = gr.Plot(show_label=False, format=_TREND_CFG["format"])
                    # 기사·SNS 패널: 이번 턴에 가져온 social payload에서 렌더(새 fetch/timer 없음).
                    with gr.Accordion(_panel_title(), open=False):
                        news_sns_html = gr.HTML(_render_news_sns_html(), elem_id="news_sns")

            # Timer는 항상 active(프론트엔드가 active=True를 보고 JS interval을 건다).
            # 켜고/끄기는 Timer의 active 토글이 아니라 콜백 안에서 체크박스 값으로 게이팅한다.
            # (Gradio 6.6.0에서 .change로 gr.Timer(active=on)를 돌려줘도 토글이 반영되지 않는 문제 회피)
            poll_timer = gr.Timer(value=POLL_INTERVAL, active=True)
            social_timer = gr.Timer(value=SOCIAL_POLL_INTERVAL, active=True)
            # 기사 전용 타이머. SNS 타이머와 주기·출력이 모두 다르므로 따로 둔다.
            news_timer = gr.Timer(value=_NEWS_CFG.get("poll_interval", 300), active=True)

        # ============================
        # Events: 설정 화면
        # ============================

        def on_scenario_change(key):
            s = CHATBOT_SCENARIOS.get(key, CHATBOT_SCENARIOS["none"])
            if user:
                # --user 고정 시 시나리오가 사용자 드롭다운을 되돌리지 않는다 (데모 좌표 유지).
                return s.get("description", ""), gr.update()
            return s.get("description", ""), s.get("user_id", "user_005")

        scenario_dd.change(
            on_scenario_change, inputs=[scenario_dd],
            outputs=[scenario_desc, user_dd],
        )

        def on_start(scenario_key, user_id, llm, sources):
            # 새 대화 시작 시 추이 버퍼 + 전환 상태 초기화 (이전 세션 carry-over 방지).
            with _trend_lock:
                for k in ("label", "pm25", "pm10", "co2"):
                    _sensor_trend[k] = []
                _sensor_trend["last_eid"] = None
            _last_anomaly_state["anomaly"] = False
            _chat_start_time["t"] = datetime.now()  # 시스템 이벤트 시간 기준점
            # 첫 tick(과 알림형 첫 말풍선)보다 먼저 커서를 옮겨야 이전 실행의 화재 구간이 새어 나오지 않는다.
            _seek_scenario_row(scenario_key)
            _ACTIVE_USER["v"] = user_id   # 기사 거리 계산에 쓸 유효 사용자(타이머 렌더에서도 참조)
            source = _sources_to_source(sources)  # 체크박스 선택 → 기존 source 문자열
            s = CHATBOT_SCENARIOS.get(scenario_key, CHATBOT_SCENARIOS["none"])
            mode = s["mode"]
            use_realtime = source != "none"
            fu = s.get("followups", DEFAULT_FOLLOWUPS)

            if mode == "alert":
                if source == "iot" and _sensor_client is not None:
                    sd = _sensor_client.get_sensor_data()
                    if sd is not None:
                        _last_anomaly_state["anomaly"] = bool(sd.get("metadata", {}).get("anomaly_flag", False))
                        alert = build_chat_alert(sd)
                    else:
                        alert = "⚠ 실시간 센서 서버(/sensor/latest)에 연결할 수 없습니다. 시연 시 IoT 서버를 먼저 기동해 주세요."
                elif source == "social":
                    alert = _news_opening_block(user_id) or s["bot_alert"]
                elif source == "both":
                    blocks = []
                    if _sensor_client is not None:
                        sd = _sensor_client.get_sensor_data()
                        if sd is not None:
                            _last_anomaly_state["anomaly"] = bool(sd.get("metadata", {}).get("anomaly_flag", False))
                            blocks.append(build_chat_alert(sd))
                        else:
                            blocks.append("⚠ 실시간 센서 서버(/sensor/latest)에 연결할 수 없습니다.")
                    opening = _news_opening_block(user_id)
                    if opening:
                        blocks.append(opening)
                    # 마크다운 수평선(---)은 여백이 커서 첫 말풍선에 빈 띠가 생긴다. 빈 줄로만 구분.
                    alert = "\n\n".join(b.strip() for b in blocks) if blocks else s["bot_alert"]
                else:
                    alert = s["bot_alert"]
                history = [{"role": "assistant", "content": alert}]
                suggested = ""
            else:
                history = []
                suggested = s.get("user_query", "")

            title = "## 재난 특화 챗봇"

            # 기사·SNS 패널을 대화 시작 시점에 채운다(첫 턴 전에도 비어 있지 않도록).
            # 캐시가 비어 있으면 첫 턴과 동일한 경로(get_social_context)로 채운다. 새 fetch 경로/타이머 없음.
            if _social_cache.get("data") is None:
                get_social_context(user_id)
            panel_html = _render_news_sns_html()

            return (
                gr.update(visible=False),
                gr.update(visible=True),
                scenario_key, mode, user_id, source, use_realtime, llm,
                history, {"text": suggested, "files": []}, title, [],
                gr.update(value=fu[0] if len(fu) > 0 else ""),
                gr.update(value=fu[1] if len(fu) > 1 else ""),
                gr.update(value=fu[2] if len(fu) > 2 else ""),
                panel_html,
                _render_user_loc(user_id),
                True,
            )

        start_btn.click(
            on_start,
            inputs=[scenario_dd, user_dd, llm_radio, source_cbg],
            outputs=[
                setup_screen, chat_screen,
                scenario_state, mode_state, user_state, source_state, rt_state, llm_state,
                chatbot, user_input, chat_title, fired_events_state,
                fup_btn1, fup_btn2, fup_btn3, news_sns_html, user_loc, chat_active_state,
            ],
        )

        # ============================
        # Events: 채팅 화면
        # ============================

        back_btn.click(
            # 설정 화면으로 나가면 Timer가 이전 세션 history를 다시 쓰지 못하게 게이트를 닫는다.
            lambda: (gr.update(visible=True), gr.update(visible=False), False),
            outputs=[setup_screen, chat_screen, chat_active_state],
        )

        def on_send(mm, history, mode, uid, dsrc, urt, skey, llm, fired):
            text, image = _mm_parts(mm)
            new_history, new_fired = respond(text, history, mode, uid, dsrc, urt, skey, llm, fired, image)
            # 입력 바는 요청이 끝난 뒤에만 비운다(이미지가 요청에 실린 뒤 초기화).
            # 턴 후 social context가 갱신된 시점에 기사·SNS 패널도 함께 새로고침(추가 폴링 없음).
            return new_history, _mm_empty(), new_fired, _render_news_sns_html()

        send_inputs = [
            user_input, chatbot, mode_state, user_state,
            source_state, rt_state, scenario_state, llm_state,
            fired_events_state,
        ]
        send_outputs = [chatbot, user_input, fired_events_state, news_sns_html]

        user_input.submit(on_send, inputs=send_inputs, outputs=send_outputs)

        def on_followup(btn_text, mm, history, mode, uid, dsrc, urt, skey, llm, fired):
            _, image = _mm_parts(mm)
            new_history, new_fired = respond(btn_text, history, mode, uid, dsrc, urt, skey, llm, fired, image)
            return new_history, _mm_empty(), new_fired, _render_news_sns_html()

        fup_inputs = [
            user_input, chatbot, mode_state, user_state,
            source_state, rt_state, scenario_state, llm_state,
            fired_events_state,
        ]
        for btn in [fup_btn1, fup_btn2, fup_btn3]:
            btn.click(on_followup, inputs=[btn] + fup_inputs, outputs=send_outputs)

        clear_btn.click(_reset_chat, outputs=[chatbot, user_input, fired_events_state, last_event_state])

        # Timer는 항상 active. 체크박스 값을 tick 콜백에 입력으로 넣어 게이팅(꺼져 있으면 early-return).
        poll_timer.tick(poll_sensor,
                        inputs=[last_event_state, chatbot, live_toggle, scenario_state, fired_events_state,
                                chat_active_state],
                        outputs=[chatbot, last_event_state, status_bar, sensor_detail, gauge_html,
                                 sensor_trend_plot, alert_banner, sensor_acc, fired_events_state])
        social_timer.tick(poll_social, inputs=[social_toggle], outputs=None)
        # 기사 패널만 출력한다. chatbot이나 State를 여기 붙이면 안 된다.
        news_timer.tick(poll_news, inputs=None, outputs=[news_sns_html])

    return demo


if __name__ == "__main__":
    import argparse
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("port", nargs="?", type=int, default=None,
                        help="포트 (미지정 시 PORT env, 그다음 7862)")
    parser.add_argument("--scenario", default="alert_excel_fire", choices=_SETUP_SCENARIO_KEYS,
                        help="초기 시나리오 (scenario_dd 기본값)")
    parser.add_argument("--sources", default="iot,social",
                        help="초기 데이터 소스 (쉼표구분: iot,social). 빈 값이면 모두 해제")
    parser.add_argument("--event-scale", type=float, default=1.0,
                        help="SYSTEM_EVENTS trigger_after_seconds 배율 (>0). 예: 0.3이면 150s 이벤트가 ~45s에 발동")
    parser.add_argument("--incident-radius-km", type=float, default=5.0,
                        help="사용자 좌표 기준 incident 반영 반경 (km, >0). 밖의 사건은 배너/프롬프트에서 제외")
    parser.add_argument("--pin-snapshot", default="",
                        help="스냅샷 디렉터리 내 파일명을 고정해 매번 같은 SNS 데이터를 사용 (데모 재현성)")
    parser.add_argument("--user", default="", choices=[""] + list(USER_PROFILES),
                        help="사용자 프로필 고정. 시나리오의 user_id가 드롭다운을 되돌리지 않는다")
    parser.add_argument("--show-followups", action="store_true",
                        help="후속 질문(샘플 대화) 버튼 노출. 기본은 숨김")
    parser.add_argument("--panel-sections", default="news",
                        help="우측 패널에 표시할 섹션 (쉼표구분: news,sns). 기본은 기사만. "
                             "빈 값이면 패널 전체 숨김")
    # 기사 패널: 기본이 fixture인 이유는 훈련·보도자료만 잡히는 날 live 결과가 0건이 될 수 있어서다.
    # SNS의 --pin-snapshot이 하던 재현성 보장을 뉴스 쪽에서 대신한다.
    parser.add_argument("--news-source", choices=["off", "api", "fixture", "auto"], default="auto",
                        help="기사 출처. auto=실시간 수집 후 0건이거나 실패하면 fixture로 대체(기본), "
                             "api=실시간만, fixture=저장된 덤프만, off=섹션 비움")
    parser.add_argument("--news-fixture", default="news_fixture.json",
                        help="--news-source fixture일 때 읽을 JSON 경로")
    parser.add_argument("--news-location", default="서울")
    parser.add_argument("--news-keyword", default="화재",
                        help="수집기 기본값(화재 발생)은 기사 수가 절반 이하라 쓰지 않는다")
    parser.add_argument("--news-display", type=int, default=100)
    parser.add_argument("--news-sort", default="date")
    parser.add_argument("--news-max-age-hours", type=int, default=24)
    parser.add_argument("--news-max-items", type=int, default=5)
    parser.add_argument("--news-summary", choices=["on", "off"], default="on",
                        help="첫 말풍선의 기사 헤드라인 GPT 요약. off면 최근접 재난 문구만 쓴다")
    parser.add_argument("--news-incident-gate", choices=["on", "off"], default="on",
                        help="뉴스 재난에 --incident-radius-km 반경 게이트 적용. "
                             "on이면 반경 밖 화재는 '없음'으로 표시(스냅샷으로 넘어가지 않음)")
    parser.add_argument("--incident-source", choices=["news", "snapshot"], default="news",
                        help="채팅의 '가장 가까운 재난' 출처. news=실시간 기사(기본), "
                             "snapshot=기존 스냅샷 incidents")
    parser.add_argument("--news-dup-window-hours", type=int, default=6,
                        help="같은 사건으로 묶을 시간 창(시간). (동/구, 시간버킷)이 같으면 한 사건")
    parser.add_argument("--news-radius-km", type=float, default=10.0,
                        help="이 반경 안이면 거리 앞에 '근접'을 붙인다. 거리 표시 자체를 막지도, "
                             "기사를 걸러내지도 않는다")
    parser.add_argument("--news-poll-interval", type=int, default=300,
                        help="기사 갱신 주기(초). SNS 타이머와 분리되어 있다")
    parser.add_argument("--start-row", type=int, default=None,
                        help="센서 jsonl replay 시작 행을 강제 지정. 지정하면 모든 시나리오의 start_row를 덮어쓴다")
    # 추이 그래프. gr.Plot은 Figure를 data:image/{format};base64 로 직렬화해 <img>에 넣는다.
    # svg를 고르면 MIME이 image/svg(미등록 타입)로 나가 브라우저가 렌더를 거부한다 —
    # 그래서 기본은 png + 명시 dpi다.
    parser.add_argument("--trend-format", choices=["png", "webp", "svg"], default="png",
                        help="추이 그래프 이미지 형식. svg는 gradio 6.6.0이 image/svg+xml이 아닌 "
                             "image/svg로 내보내 브라우저가 렌더하지 못한다")
    parser.add_argument("--trend-dpi", type=int, default=200,
                        help="추이 그래프 DPI (기본 200). --trend-figsize와 곱해 픽셀 크기가 정해진다")
    parser.add_argument("--trend-figsize", default="5.0,4.0",
                        help="추이 그래프 크기 '가로,세로'(인치)")
    parser.add_argument("--trend-co2-ratio", type=float, default=1.0,
                        help="CO2 패널 높이 비율(PM 패널 대비). 기본 1.0 = 세 패널 높이 동일")
    parser.add_argument("--trend-ylim", default="",
                        help="채널별 고정 y범위 '채널:하한:상한' 쉼표 구분 "
                             "(예: PM2.5:0:250,CO2:0:1500). 미지정 시 게이지 스케일 최대를 쓴다")
    parser.add_argument("--trend-time-format", default="auto",
                        help="x축 시각 형식(strftime). auto=구간이 10분 미만이면 초까지 표시 "
                             "(jsonl 재생은 5초 간격이라 HH:MM이면 전부 같은 값으로 찍힌다)")
    parser.add_argument("--trend-font", default="",
                        help="추이 그래프 폰트 패밀리. 미지정 시 한글 글리프가 있는 폰트를 우선 탐색")
    parser.add_argument("--secrets", default=str(secrets_loader.DEFAULT_SECRETS_PATH),
                        help="비밀 설정 YAML 경로 (기본 config/secrets.yaml). "
                             "config/secrets.example.yaml을 복사해 채우세요")
    parser.add_argument("--share", action="store_true",
                        help="Gradio 공개 링크(share 터널) 생성. 기본 False(내부 uvicorn 구동)")
    parser.add_argument("--db", default=DEFAULT_DB,
                        help="Milvus db 파일. Milvus Lite는 한 파일을 한 프로세스만 열 수 있어, "
                             "데모와 동시에 띄우려면 사본 경로를 지정해야 한다")
    args = parser.parse_args()

    # 기동 중 설정 오류는 한국어 한 줄로 끝낸다(트레이스백 억제). UI가 뜨기 직전에 해제한다.
    def _startup_excepthook(exc_type, exc, tb):
        if issubclass(exc_type, ValueError):
            sys.stderr.write(f"오류: {exc}\n")
            raise SystemExit(2)
        sys.__excepthook__(exc_type, exc, tb)
    sys.excepthook = _startup_excepthook

    # 비밀값 검증. 현재 인자로 켜진 기능에 필요한 키만 요구한다.
    secrets_loader.DEFAULT_SECRETS_PATH = Path(args.secrets)
    # GPT는 UI에서 고르는 기본 LLM이므로 항상 필요하다.
    required = ["openai_api_key"]
    if args.news_source in ("api", "auto"):
        required += ["naver_client_id", "naver_client_secret"]
    # 지오코딩은 거리·주변 재난 표시에만 쓰이므로 뉴스 패널이 켜져 있을 때만 필요하다.
    if args.news_source != "off":
        required.append("kakao_rest_api_key")
    try:
        secrets_loader.require(sorted(set(required)), path=args.secrets)
    except secrets_loader.SecretsError as e:
        parser.exit(2, f"{e}\n")

    sources = [t.strip() for t in args.sources.split(",") if t.strip()]
    bad = [t for t in sources if t not in _SOURCE_TOKENS]
    if bad:
        raise ValueError(f"알 수 없는 데이터 소스 토큰: {bad} (가능: {list(_SOURCE_TOKENS)})")
    if args.event_scale <= 0:
        raise ValueError(f"--event-scale은 0보다 커야 합니다: {args.event_scale}")
    if args.incident_radius_km <= 0:
        raise ValueError(f"--incident-radius-km는 0보다 커야 합니다: {args.incident_radius_km}")
    if args.pin_snapshot:
        pinned = Path(SOCIAL_SNAPSHOT_DIR) / args.pin_snapshot
        if not pinned.is_file():
            raise ValueError(f"--pin-snapshot 파일이 없습니다: {pinned}")
    panel_sections = [t.strip() for t in args.panel_sections.split(",") if t.strip()]
    bad_sections = [t for t in panel_sections if t not in _PANEL_SECTION_TOKENS]
    if bad_sections:
        raise ValueError(f"알 수 없는 패널 섹션: {bad_sections} (가능: {list(_PANEL_SECTION_TOKENS)})")
    _EVENT_SCALE["v"] = args.event_scale
    _INCIDENT_RADIUS_KM["v"] = args.incident_radius_km
    _PIN_SNAPSHOT["v"] = args.pin_snapshot
    _PANEL_SECTIONS["v"] = tuple(panel_sections)
    _NEWS_CFG.update({
        "source": args.news_source,
        "fixture": args.news_fixture,
        "location": args.news_location,
        "keyword": args.news_keyword,
        "display": args.news_display,
        "sort": args.news_sort,
        "max_age_hours": args.news_max_age_hours,
        "max_items": args.news_max_items,
        "poll_interval": args.news_poll_interval,
        "dup_window_hours": args.news_dup_window_hours,
        "incident_source": args.incident_source,
        "summary": args.news_summary,
        "incident_gate": args.news_incident_gate,
    })
    if args.news_radius_km <= 0:
        raise ValueError(f"--news-radius-km는 0보다 커야 합니다: {args.news_radius_km}")
    _NEWS_RADIUS_KM["v"] = args.news_radius_km
    if args.trend_dpi <= 0:
        raise ValueError(f"--trend-dpi는 0보다 커야 합니다: {args.trend_dpi}")
    if not 0 < args.trend_co2_ratio <= 1:
        raise ValueError(f"--trend-co2-ratio는 0 초과 1 이하여야 합니다: {args.trend_co2_ratio}")
    figsize = tuple(float(p) for p in args.trend_figsize.split(","))
    if len(figsize) != 2 or figsize[0] <= 0 or figsize[1] <= 0:
        raise ValueError(f"--trend-figsize 형식은 '가로,세로'(인치, 양수)입니다: {args.trend_figsize}")
    ylim = {}
    for part in [p for p in args.trend_ylim.split(",") if p.strip()]:
        bits = part.split(":")
        if len(bits) != 3 or bits[0] not in GAUGE_THRESHOLDS:
            raise ValueError(f"--trend-ylim 형식은 '채널:하한:상한'입니다 "
                             f"(채널은 {', '.join(GAUGE_THRESHOLDS)}): {part}")
        ylim[bits[0]] = (float(bits[1]), float(bits[2]))
        if ylim[bits[0]][0] >= ylim[bits[0]][1]:
            raise ValueError(f"--trend-ylim 하한이 상한보다 큽니다: {part}")
    _TREND_CFG.update({"format": args.trend_format, "dpi": args.trend_dpi, "figsize": figsize,
                       "co2_ratio": args.trend_co2_ratio, "ylim": ylim, "font": args.trend_font,
                       "time_format": args.trend_time_format})
    apply_trend_style()
    _ACTIVE_USER["v"] = args.user or "user_005"
    # fixture가 필요한 모드(fixture, auto의 폴백)인데 파일이 없으면 여기서 멈춘다.
    if args.news_source in ("fixture", "auto") and not Path(args.news_fixture).is_file():
        raise ValueError(f"--news-fixture 파일이 없습니다: {args.news_fixture} "
                         f"(python news_client.py --dump {args.news_fixture} 로 먼저 만드세요)")
    _refresh_news_cache()
    logger.info(f"News source: {args.news_source} | 항목 {len(_NEWS_CACHE['items'])}건"
                + (f" | fallback={_NEWS_CACHE['fallback']}" if _NEWS_CACHE.get("fallback") else "")
                + (f" | error={_NEWS_CACHE['error']}" if _NEWS_CACHE["error"] else ""))
    if not Path(args.db).is_file():
        raise ValueError(f"--db 파일이 없습니다: {args.db}")
    _DB_FILE["v"] = args.db
    _auto_init()
    # 범위 검사는 클라이언트가 만들어진 뒤에만 가능하다(행 수를 알아야 하므로).
    if args.start_row is not None:
        if _sensor_client is None or _sensor_client.source != "jsonl":
            logger.warning("--start-row는 jsonl replay 모드에서만 적용됩니다. endpoint 모드이므로 무시합니다.")
        else:
            n_rows = _sensor_client.row_count()
            if not 0 <= args.start_row < n_rows:
                raise ValueError(f"--start-row 범위를 벗어났습니다: {args.start_row} (가능: 0~{n_rows - 1})")
            _START_ROW["v"] = args.start_row
            logger.info(f"Sensor start row 강제 지정: {args.start_row} (시나리오 start_row 무시)")
    # 유효 사용자와 좌표를 PINNED 줄 옆에 찍어, 잘못된 사용자로 띄운 것을 한눈에 보이게 한다.
    _eff_uid = args.user or "user_005"
    _eff = USER_PROFILES.get(_eff_uid, {})
    logger.info(f"Effective user: {_eff_uid} ({_eff.get('name')} / {_eff.get('location')}) "
                f"lat={_eff.get('lat')} lon={_eff.get('lon')} "
                f"[{'--user 고정' if args.user else '드롭다운 기본값, 시나리오가 변경 가능'}] "
                f"radius={args.incident_radius_km:g}km")
    # 포트: 기존 positional arg(python app.py 7862) 우선, 없으면 PORT env, 그다음 7862 기본값.
    port = args.port if args.port is not None else int(os.environ.get("PORT", 7862))
    demo = create_interface(scenario=args.scenario, sources=sources, user=args.user,
                            show_followups=args.show_followups)
    sys.excepthook = sys.__excepthook__   # 기동 완료: 이후 예외는 원래대로 트레이스백
    # Gradio UI + FastAPI 푸시 수신 라우트(/sensor/alert)를 같은 포트/프로세스에 mount.
    # css_paths가 실제로 브라우저에 CSS를 전달하는 경로다 (gr.Blocks(css=...)는 6.6.0에서 무시됨).
    css_file = PROJECT_DIR / "static" / "app.css"
    if not css_file.is_file():
        raise ValueError(f"CSS 파일이 없습니다: {css_file}")
    if args.share:
        # share 터널은 demo.launch 경로에서만 지원된다(uvicorn 직접 구동에는 없음).
        # launch가 만든 앱에 푸시 라우트를 등록해 share 모드에서도 /sensor/alert를 유지한다.
        launched_app, local_url, share_url = demo.launch(
            server_name="0.0.0.0", server_port=port, share=True,
            css_paths=[str(css_file)], prevent_thread_lock=True,
        )
        launched_app.post("/sensor/alert")(sensor_alert)
        logger.info("=" * 66)
        logger.info(f"PUBLIC SHARE URL: {share_url}")
        logger.info(f"LOCAL URL       : {local_url}")
        logger.info(f"PUSH ENDPOINT   : {local_url.rstrip('/')}/sensor/alert")
        logger.info("=" * 66)
        demo.block_thread()
    else:
        app = gr.mount_gradio_app(fastapi_app, demo, path="/", css_paths=[str(css_file)])
        # 푸시 수신 URL: http://<server-ip>:<port>/sensor/alert
        uvicorn.run(app, host="0.0.0.0", port=port)