"""
Geocoding & Distance Utilities

- Kakao Maps Geocoding API (키 있으면 실제 주소→좌표 변환)
- Fallback: 주요 재난 장소 하드코딩 좌표
- Haversine 거리 계산
"""

import math
import os
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict

import requests

logger = logging.getLogger(__name__)

import secrets_loader

KNOWN_LOCATIONS: Dict[str, Tuple[float, float]] = {
    "SPC삼립 시화공장": (37.3398, 126.7281),
    "시화공장": (37.3398, 126.7281),
    "시화산업단지": (37.3400, 126.7300),
    "서울역": (37.5547, 126.9707),
    "강남역": (37.4979, 127.0276),
    "광화문": (37.5760, 126.9769),
    "여의도": (37.5219, 126.9245),
    "인천공항": (37.4602, 126.4407),
    "부산역": (35.1152, 129.0403),
    "해운대": (35.1587, 129.1604),
    "대구역": (35.8792, 128.6283),
    "울산 석유화학단지": (35.5028, 129.3658),
    "여수 산업단지": (34.7604, 127.6622),
    "포항제철소": (36.0190, 129.3702),
    "서울시 강남구 역삼동": (37.5000, 127.0365),
    "서울시 종로구 세종로": (37.5759, 126.9769),
    "부산시 해운대구 우동": (35.1631, 129.1635),
    "대구시 중구 동성로": (35.8714, 128.5956),
    "서울시 강남구": (37.5172, 127.0473),
    "서울시 종로구": (37.5735, 126.9790),
    "부산시 해운대구": (35.1631, 129.1604),
    "대구시 중구": (35.8714, 128.6014),
    "경기도 시흥시": (37.3800, 126.8030),
    "경기도 안산시": (37.3219, 126.8309),
    "인천시 남동구": (37.4488, 126.7310),
    "충남 서산시": (36.7850, 126.4502),
    "전남 여수시": (34.7604, 127.6622),
    "경북 포항시": (36.0190, 129.3435),
    "울산시 남구": (35.5384, 129.3114),
    "세종시": (36.4800, 127.2551),
}


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """두 좌표 간 직선거리 (km)"""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def geocode_kakao_doc(address: str) -> Optional[Dict]:
    """Kakao 로컬 검색 결과 문서 원본. address_name에 '서울 강남구 논현동 55-16'처럼
    자치구가 들어 있어, 좌표 외에 행정구역이 필요한 호출부가 이 함수를 쓴다."""
    key = secrets_loader.get("kakao_rest_api_key")
    if not key:
        return None
    resp = requests.get(
        "https://dapi.kakao.com/v2/local/search/keyword.json",
        headers={"Authorization": f"KakaoAK {key}"},
        params={"query": address, "size": 1},
        timeout=5,
    )
    if resp.status_code != 200:
        logger.warning(f"Kakao API error: {resp.status_code} {resp.text[:120]}")
        return None
    docs = resp.json().get("documents", [])
    return docs[0] if docs else None


def geocode_kakao(address: str) -> Optional[Tuple[float, float]]:
    """Kakao Maps Geocoding API로 주소 → (lat, lon) 변환"""
    doc = geocode_kakao_doc(address)
    if doc is None:
        return None
    return float(doc["y"]), float(doc["x"])


def get_coordinates(address: str) -> Optional[Tuple[float, float]]:
    """주소 → 좌표. Kakao API 우선, 없으면 하드코딩 fallback."""
    coords = geocode_kakao(address)
    if coords:
        logger.info(f"Geocoded via Kakao: {address} → {coords}")
        return coords
    for key, val in KNOWN_LOCATIONS.items():
        if key in address or address in key:
            logger.info(f"Geocoded via fallback: {address} → {val}")
            return val
    return None


def get_distance_info(
    user_lat: Optional[float],
    user_lon: Optional[float],
    disaster_location: str,
    disaster_coords: Optional[Tuple[float, float]] = None,
) -> str:
    """사용자 좌표 + 재난 위치 텍스트 → 거리 정보 문자열 (프롬프트 주입용)"""
    if user_lat is None or user_lon is None:
        return "[거리 정보] 사용자 위치 미지정 — 거리 판단 불가"

    if disaster_coords is None:
        disaster_coords = get_coordinates(disaster_location)
    if disaster_coords is None:
        return f"[거리 정보] 재난 발생지 '{disaster_location}' 좌표 확인 불가 — 거리 판단 불가"

    dist = haversine(user_lat, user_lon, disaster_coords[0], disaster_coords[1])

    if dist < 1:
        danger = "즉각 대피 필요 (1km 이내)"
    elif dist < 3:
        danger = "주의 필요 — 연기·유해가스 영향 가능 범위"
    elif dist < 10:
        danger = "간접 영향 가능 — 대기질 확인 권장"
    else:
        danger = "직접 위험 범위 밖 — 상황 모니터링 권장"

    return (
        f"[거리 정보] 재난 발생지: {disaster_location} ({disaster_coords[0]:.4f}, {disaster_coords[1]:.4f})\n"
        f"  사용자와의 직선거리: 약 {dist:.1f}km\n"
        f"  위험도 판단: {danger}"
    )
