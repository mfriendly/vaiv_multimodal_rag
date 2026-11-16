"""
실시간 데이터 수집 모듈
- Disaster-Response-Agent MCP 서버 함수 포팅
- API 키 없을 때 자동 Mock 모드
"""

import os
import json
import logging
import requests
import urllib3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

from social_api import MOCK_SOCIAL_DATA

logging.basicConfig(level=logging.INFO)
import secrets_loader

logger = logging.getLogger(__name__)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Mock 뉴스 데이터 (rag_incidents JSON 기반)
def _load_mock_incidents() -> List[Dict]:
    """rag_incidents JSON에서 Mock 재난 사건 데이터 로드"""
    jsonl_dir = Path(__file__).parent
    candidates = sorted(jsonl_dir.glob("rag_incidents_*.json"), reverse=True)
    if candidates:
        with open(candidates[0], 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get("documents", [])
    return []

_MOCK_INCIDENTS = _load_mock_incidents()

MOCK_NEWS = [
    {
        "title": "SPC삼립 시화공장 화재 발생, 3명 병원 이송",
        "description": "SPC삼립 시화공장에서 화재 발생. 12명 근로자 중 3명 연기 흡입으로 병원 이송.",
        "source": "크롤링 수집",
        "published_at": "2026-02-16 13:09:32"
    },
    {
        "title": "경기 구리시 갈매동 산불 발생",
        "description": "경기도 구리시 갈매동에서 산불 발생. 습도 40%, 피해 면적 집계 중.",
        "source": "공공데이터포털",
        "published_at": "2026-02-16 11:00:28"
    }
]

MOCK_FOREST_FIRES = [
    {
        "location": "충청남도 예산군 신암면",
        "occurred_at": "2026-02-16 12:57:15",
        "humidity": "36%",
        "damage_area": 0
    },
    {
        "location": "대구광역시 군위군 부계면",
        "occurred_at": "2026-02-16 12:46:41",
        "humidity": "37%",
        "damage_area": 0
    }
]

MOCK_WEATHER_WARNINGS = [
    {
        "type": "건조주의보",
        "region": "경기도 일부 지역",
        "issued_at": "2026-02-16 09:00:00",
        "content": "대기 건조로 화재 위험 높음. 불씨 관리 주의 요망."
    }
]


# ============================================================
# YouTube 데이터
# ============================================================

def get_youtube_videos(query: str, max_results: int = 5) -> List[Dict]:
    """YouTube 동영상 검색. API 키 없으면 Mock 반환."""
    api_key = secrets_loader.get("youtube_api_key")
    if not api_key:
        logger.info("YOUTUBE_API_KEY 없음 → Mock 반환")
        return MOCK_SOCIAL_DATA["youtube"]["videos"][:max_results]

    try:
        from googleapiclient.discovery import build
        youtube = build("youtube", "v3", developerKey=api_key)
        resp = youtube.search().list(
            q=query, part="snippet", maxResults=max_results,
            order="date", type="video"
        ).execute()
        items = resp.get("items", [])
        return [
            {
                "video_id": it["id"]["videoId"],
                "title": it["snippet"]["title"],
                "channel": it["snippet"]["channelTitle"],
                "published_at": it["snippet"]["publishedAt"][:10],
                "description": it["snippet"]["description"][:100]
            }
            for it in items
        ]
    except Exception as e:
        logger.warning(f"YouTube API 오류: {e} → Mock 반환")
        return MOCK_SOCIAL_DATA["youtube"]["videos"][:max_results]


# ============================================================
# Threads 데이터
# ============================================================

def get_threads_posts(query: str, max_results: int = 5) -> List[Dict]:
    """Threads 게시물 검색. API 키 없으면 Mock 반환."""
    access_token = secrets_loader.get("threads_access_token")
    if not access_token:
        logger.info("THREADS_ACCESS_TOKEN 없음 → Mock 반환")
        return MOCK_SOCIAL_DATA["threads"]["posts"][:max_results]

    base_url = "https://graph.threads.net/v1.0"
    try:
        resp = requests.get(
            f"{base_url}/keyword_search",
            params={
                'q': query, 'search_mode': 'TAG', 'search_type': 'RECENT',
                'access_token': access_token,
                'fields': 'id,text,timestamp,author_id,permalink',
                'limit': max_results
            },
            timeout=10
        )
        resp.raise_for_status()
        posts = resp.json().get('data', [])
        return [
            {
                "post_id": p.get("id"),
                "text": p.get("text", "")[:200],
                "timestamp": p.get("timestamp"),
                "permalink": p.get("permalink")
            }
            for p in posts[:max_results]
        ]
    except Exception as e:
        logger.warning(f"Threads API 오류: {e} → Mock 반환")
        return MOCK_SOCIAL_DATA["threads"]["posts"][:max_results]


# ============================================================
# 네이버 뉴스
# ============================================================

def get_naver_news(query: str, display: int = 5) -> List[Dict]:
    """네이버 뉴스 검색. API 키 없으면 Mock 반환."""
    client_id = secrets_loader.get("naver_client_id")
    client_secret = secrets_loader.get("naver_client_secret")
    if not client_id or not client_secret:
        logger.info("NAVER API 키 없음 → Mock 반환")
        return MOCK_NEWS[:display]

    try:
        resp = requests.get(
            "https://openapi.naver.com/v1/search/news.json",
            params={'query': query, 'display': display, 'sort': 'date'},
            headers={
                'X-Naver-Client-Id': client_id,
                'X-Naver-Client-Secret': client_secret
            },
            timeout=5
        )
        resp.raise_for_status()
        items = resp.json().get("items", [])
        return [
            {
                "title": it.get("title", "").replace("<b>", "").replace("</b>", ""),
                "description": it.get("description", "").replace("<b>", "").replace("</b>", ""),
                "source": it.get("originallink", ""),
                "published_at": it.get("pubDate", "")
            }
            for it in items
        ]
    except Exception as e:
        logger.warning(f"네이버 뉴스 API 오류: {e} → Mock 반환")
        return MOCK_NEWS[:display]


# ============================================================
# 산불 정보
# ============================================================

def get_forest_fires(search_date: Optional[str] = None) -> List[Dict]:
    """산불 정보 조회. API 키 없으면 Mock 반환."""
    if search_date is None:
        search_date = datetime.now().strftime("%Y%m%d")

    api_key = secrets_loader.get("forest_fires_api_key")
    if not api_key:
        logger.info("FOREST_FIRES_API_KEY 없음 → Mock 반환")
        return MOCK_FOREST_FIRES

    try:
        resp = requests.get(
            "https://www.safetydata.go.kr/V2/api/DSSP-IF-10346",
            params={
                "serviceKey": api_key, "returnType": "json",
                "pageNo": "1", "numOfRows": "20", "startDt": search_date
            },
            verify=False, timeout=10
        )
        resp.raise_for_status()
        body = resp.json().get("body", [])
        return [
            {
                "location": item.get("frfrAddrNm", ""),
                "occurred_at": item.get("frfrOcrrDt", ""),
                "humidity": item.get("hmdt", ""),
                "damage_area": item.get("dmgAr", 0)
            }
            for item in (body if isinstance(body, list) else [])
        ]
    except Exception as e:
        logger.warning(f"산불 API 오류: {e} → Mock 반환")
        return MOCK_FOREST_FIRES


# ============================================================
# 기상 특보
# ============================================================

def get_weather_warnings(search_date: Optional[str] = None) -> List[Dict]:
    """기상청 기상 특보 조회. API 키 없으면 Mock 반환."""
    if search_date is None:
        search_date = datetime.now().strftime("%Y%m%d")

    api_key = secrets_loader.get("kma_weather_api_key")
    if not api_key:
        logger.info("KMA_WEATHER_API_KEY 없음 → Mock 반환")
        return MOCK_WEATHER_WARNINGS

    try:
        resp = requests.get(
            "https://www.safetydata.go.kr/V2/api/DSSP-IF-00044",
            params={
                "serviceKey": api_key, "returnType": "json",
                "pageNo": "1", "numOfRows": "20", "inqDt": search_date
            },
            verify=False, timeout=10
        )
        resp.raise_for_status()
        body = resp.json().get("body", [])
        return [
            {
                "type": item.get("wrngNm", ""),
                "region": item.get("wrngAreaNm", ""),
                "issued_at": item.get("inqDt", ""),
                "content": item.get("wrngCn", "")
            }
            for item in (body if isinstance(body, list) else [])
        ]
    except Exception as e:
        logger.warning(f"기상특보 API 오류: {e} → Mock 반환")
        return MOCK_WEATHER_WARNINGS


# ============================================================
# IoT 센서 데이터 (JSONL)
# ============================================================

def load_sensor_data_from_jsonl(jsonl_path: Optional[str] = None, index: int = 0, anomaly: bool = False) -> Dict:
    """JSONL에서 센서 데이터 로드. anomaly=True면 anomaly_flag 강제 설정."""
    if jsonl_path is None:
        jsonl_path = str(Path(__file__).parent / "gen-ai-for-disaster-detection-json.jsonl")

    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"sensor jsonl not found: {jsonl_path}")

    with open(path, 'r') as f:
        for i, line in enumerate(f):
            if i == index:
                data = json.loads(line.strip())
                if anomaly:
                    data['metadata']['anomaly_flag'] = True
                return data

    logger.warning(f"index {index} 없음 → 첫 번째 데이터 반환")
    with open(path, 'r') as f:
        data = json.loads(f.readline().strip())
        if anomaly:
            data['metadata']['anomaly_flag'] = True
        return data


# 전 구간 2147483647(dead-channel 센티널)이라 표시/통계에서 제외하는 채널
DEAD_CHANNELS = ("MQ131_O3_ppb",)
# CO2/PM 채널의 결측 센티널
MISSING_SENTINEL = -1


def get_sensor_summary_text(sensor_json: Dict, channels=None) -> str:
    """센서 JSON을 텍스트 요약으로 변환 (sensor_encoder 없이 경량 버전).
    DEAD_CHANNELS는 제외하고, 결측(-1 등 유효값 없음)은 '-'로 표시한다.
    channels가 주어지면 그 채널만 그 순서대로 출력한다 (화면 표시용). None이면 전체."""
    meta = sensor_json.get("metadata", sensor_json.get("sen_meta", {}))
    data = sensor_json.get("data", {})
    sensor_info = meta.get("sensor", {})

    lines = []
    device_id = sensor_info.get("device_id", meta.get("device_id", "unknown"))
    lines.append(f"센서 디바이스: {device_id}")

    loc = meta.get("location", {})
    if loc:
        lines.append(f"위치: 위도 {loc.get('lat', 'N/A')}, 경도 {loc.get('lon', 'N/A')}")

    anomaly = meta.get("anomaly_flag", False)
    disaster_type = meta.get("disaster_type", {})
    if anomaly:
        main_tag = disaster_type.get("main_tag", "unknown") if isinstance(disaster_type, dict) else disaster_type
        lines.append(f"⚠️ 이상 감지: {main_tag}")
    else:
        lines.append("상태: 정상")

    units = sensor_info.get("units", {})
    import numpy as np
    keys = list(channels) if channels else list(data.keys())
    for key in keys:
        vals = data.get(key)
        if key == "blob_uri" or key in DEAD_CHANNELS or not isinstance(vals, list):
            continue
        nums = [v for v in vals
                if v is not None and v != MISSING_SENTINEL and abs(v) < 2_000_000_000]
        unit = units.get(key, "")
        if not nums:
            lines.append(f"- {key}: -")
        elif key in ("PM10", "PM2.5", "CO2"):
            avg = float(np.mean(nums))
            mx = float(np.max(nums))
            lines.append(f"- {key}: 평균 {avg:.2f}, 최대 {mx:.2f}{unit}")
        else:
            avg = float(np.mean(nums))
            lines.append(f"- {key}: 평균 {avg:.2f}{unit}")

    return "\n".join(lines)


# ============================================================
# 통합 실시간 컨텍스트 수집
# ============================================================

def gather_realtime_context(
    query: str,
    include_sensor: bool = False,
    sensor_index: int = 0,
    sensor_anomaly: bool = False,
    include_social: bool = True,
    include_news: bool = True,
    include_disaster: bool = True,
    max_items: int = 3
) -> Dict[str, Any]:
    """
    모든 실시간 데이터 소스를 통합 수집하여 반환.
    각 소스는 API 키 없을 시 자동으로 Mock 모드.
    """
    context = {}

    if include_sensor:
        sensor_data = load_sensor_data_from_jsonl(anomaly=sensor_anomaly, index=sensor_index)
        context["sensor"] = {
            "data": sensor_data,
            "summary": get_sensor_summary_text(sensor_data)
        }

    if include_social:
        context["youtube"] = get_youtube_videos(query, max_results=max_items)
        context["threads"] = get_threads_posts(query, max_results=max_items)

    if include_news:
        context["news"] = get_naver_news(query, display=max_items)

    if include_disaster:
        today = datetime.now().strftime("%Y%m%d")
        context["forest_fires"] = get_forest_fires(today)
        context["weather_warnings"] = get_weather_warnings(today)

    return context


def format_realtime_context_for_prompt(context: Dict[str, Any]) -> str:
    """실시간 컨텍스트를 LLM 프롬프트용 텍스트로 변환"""
    parts = []

    if "sensor" in context:
        parts.append("=== IoT 센서 데이터 ===")
        parts.append(context["sensor"]["summary"])

    if "news" in context and context["news"]:
        parts.append("=== 최신 뉴스 ===")
        for item in context["news"][:3]:
            parts.append(f"- {item['title']}: {item.get('description', '')[:80]}")

    if "forest_fires" in context and context["forest_fires"]:
        parts.append("=== 산불 현황 ===")
        for fire in context["forest_fires"][:3]:
            parts.append(f"- {fire.get('location', '')}: {fire.get('occurred_at', '')} (습도 {fire.get('humidity', '')})")

    if "weather_warnings" in context and context["weather_warnings"]:
        parts.append("=== 기상 특보 ===")
        for warn in context["weather_warnings"][:2]:
            parts.append(f"- {warn.get('type', '')} ({warn.get('region', '')}): {warn.get('content', '')[:80]}")

    if "youtube" in context and context["youtube"]:
        parts.append("=== SNS YouTube ===")
        for v in context["youtube"][:2]:
            parts.append(f"- {v.get('title', '')}")

    if "threads" in context and context["threads"]:
        parts.append("=== SNS Threads ===")
        for p in context["threads"][:2]:
            text = p.get("text", p.get("content", ""))[:100]
            parts.append(f"- {text}")

    return "\n".join(parts) if parts else "(실시간 데이터 없음)"
