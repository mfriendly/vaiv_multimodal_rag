#!/usr/bin/env python3
"""뉴스 기사 제목/요약에서 서울 자치구를 뽑고, 사고 지점인지 판정한다.

좌표는 이 파일에 없다. 전부 geo_utils(Kakao)를 통해 조회한다.

    python news_location.py --title "서울 강서구 식당에서 불…1명 경상"
"""

import argparse
import re
from typing import Any, Dict, Optional, Tuple

from geo_utils import geocode_kakao_doc, get_coordinates

SEOUL_DISTRICTS = [
    "종로구", "중구", "용산구", "성동구", "광진구", "동대문구", "중랑구", "성북구",
    "강북구", "도봉구", "노원구", "은평구", "서대문구", "마포구", "양천구", "강서구",
    "구로구", "금천구", "영등포구", "동작구", "관악구", "서초구", "강남구", "송파구",
    "강동구",
]

# 소방서·구청 등 기관명은 사고 지점이 아니다. 인접 구 소방서가 출동하면 구가 어긋난다.
AGENCY_SPAN = re.compile(r"[가-힣A-Za-z0-9]+(?:소방서|소방본부|구청|경찰서)")

DONG_TOKEN = re.compile(r"[가-힣]{2,4}동")
# '동'으로 끝나지만 지명이 아닌 흔한 낱말
DONG_FALSE_POSITIVES = {
    "출동", "활동", "부동", "이동", "자동", "공동", "합동", "협동", "노동", "아동",
    "운동", "행동", "작동", "감동", "충동", "선동", "제동", "가동", "연동", "발동",
    "격동", "약동", "동동", "자동차동",
}

# 제목에 이 중 하나가 있어야 진행 중 사건으로 본다.
# '…에서 불' 류를 넣은 이유: 한국어 헤드라인에서 가장 흔한 형태인데 '화재'가 안 들어간다.
INCIDENT_VERBS = ("발생", "불이 나", "불이 났", "화재", "진화", "출동", "전소",
                  "대피", "폭발", "구조",
                  "에서 불", "서 불", "에 불", "불길", "화염", "연기", "소실",
                  "번져", "번지")

_COORD_CACHE: Dict[str, Optional[Tuple[float, float]]] = {}


def mask_agencies(text: str) -> str:
    """기관명 구간을 지운 작업용 텍스트. 지운 자리는 공백으로 둔다."""
    return AGENCY_SPAN.sub(" ", text or "")


def _district_in(text: str) -> Optional[str]:
    for d in SEOUL_DISTRICTS:
        if d in (text or ""):
            return d
    return None


def _dong_in(text: str) -> Optional[str]:
    for token in DONG_TOKEN.findall(text or ""):
        if token not in DONG_FALSE_POSITIVES:
            return token
    return None


def dong_to_district(dong: str) -> Optional[str]:
    """동 이름 -> 자치구. Kakao 응답의 address_name에서 읽는다(동→구 표를 만들지 않는다)."""
    doc = geocode_kakao_doc("서울특별시 " + dong)
    if doc is None:
        return None
    return _district_in(doc.get("address_name", ""))


def district_coords(district: str) -> Optional[Tuple[float, float]]:
    """자치구 -> 구청 좌표. 프로세스 내 메모이즈. 리터럴 좌표 없음."""
    if district not in _COORD_CACHE:
        _COORD_CACHE[district] = get_coordinates("서울특별시 " + district + "청")
    return _COORD_CACHE[district]


def extract_location(title: str, description: str = "") -> Dict[str, Any]:
    """제목/요약에서 구·동을 뽑고 사고 지점 여부를 판정한다."""
    title, description = title or "", description or ""
    masked_title, masked_desc = mask_agencies(title), mask_agencies(description)

    district = _district_in(masked_title)
    if district:
        field, rule, dong = "title", "district_in_title", None
    else:
        district = _district_in(masked_desc)
        if district:
            field, rule, dong = "description", "district_in_description", None
        else:
            # 구가 없으면 동으로 내려간다. 제목 우선, 없으면 요약.
            dong = _dong_in(masked_title)
            field = "title" if dong else None
            if not dong:
                dong = _dong_in(masked_desc)
                field = "description" if dong else None
            if dong:
                district = dong_to_district(dong)
                rule = "dong_geocoded" if district else "dong_unresolved"
                if not district:
                    field = None
            else:
                rule = "no_match"

    # 사고 지점 판정: 제목에서 구가 잡혔고, 제목에 사건 동사가 있을 때만.
    is_incident_site = bool(
        district and field == "title" and rule == "district_in_title"
        and any(v in title for v in INCIDENT_VERBS)
    )
    return {"district": district, "dong": dong, "field": field,
            "rule": rule, "is_incident_site": is_incident_site}


def main():
    ap = argparse.ArgumentParser(description="기사 제목/요약에서 자치구 추출")
    ap.add_argument("--title", required=True)
    ap.add_argument("--description", default="")
    args = ap.parse_args()
    loc = extract_location(args.title, args.description)
    print("제목:", args.title)
    for k, v in loc.items():
        print("  %-16s %s" % (k, v))
    if loc["district"]:
        print("  %-16s %s" % ("구청 좌표", district_coords(loc["district"])))


if __name__ == "__main__":
    main()
