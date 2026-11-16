#!/usr/bin/env python3
"""Naver 뉴스 수집기(news_api_collector)를 v4 패널이 쓰는 항목 형태로 감싼다.

collector.collect_fire_news를 in-process로 호출하고, 신선도 필터·url 중복 제거를 거쳐
_ns_item_html이 그대로 소비할 수 있는 dict 리스트를 돌려준다.

    python news_client.py --dump news_fixture.json --location 서울 --keyword 화재 --display 100
"""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "news_api_collector"))
from news_location import extract_location, district_coords  # noqa: E402

COLLECTOR_MISSING_MSG = (
    "뉴스 수집기(news_api_collector)가 설치되어 있지 않습니다. "
    "이 저장소에는 포함되지 않습니다. 실시간 기사 수집(--news-source api/auto)을 쓰려면 "
    "news_api_collector 패키지를 프로젝트 루트에 두고 "
    "NAVER_CLIENT_ID / NAVER_CLIENT_SECRET 환경변수를 설정하세요. "
    "수집기 없이 쓰려면 --news-source fixture 또는 off 로 실행하세요."
)

try:
    import collector  # noqa: E402
except ImportError:
    collector = None


class NewsApiError(RuntimeError):
    """수집기 호출 실패. 수집기가 있으면 collector.NewsApiError로 대체된다."""


# 호출부(app.py)가 collector를 직접 임포트하지 않고도 이 예외만 잡을 수 있게 재노출한다.
if collector is not None:
    NewsApiError = collector.NewsApiError

KST = timezone(timedelta(hours=9))

# 수집기 기본 keyword는 "화재 발생"이지만 기사 수가 절반 이하로 떨어진다. 여기서는 "화재"를 쓴다.
DEFAULT_LOCATION = "서울"
DEFAULT_KEYWORD = "화재"
DEFAULT_DISPLAY = 100
DEFAULT_SORT = "date"
DEFAULT_MAX_AGE_HOURS = 24
DEFAULT_MAX_ITEMS = 5
DEFAULT_DUP_WINDOW_HOURS = 6

# 수집기(collector.py, 타 팀 소유)의 화재 필터를 통과하지만 진행 중 화재 사건이 아닌 기사들.
# 실제 수집 결과에서 관찰된 것만 넣었다(산재 보도, 구청 홍보, 협약, 수사, 의정 활동 등).
EXCLUDE_PATTERNS = (
    "중대재해", "사망사고", "금속노조", "산업재해", "노동부",
    "감사패", "표창", "시상", "위촉",
    "협약", "체결", "MOU", "업무협약",
    "압수수색", "송치", "기소", "구속영장",
    "출동 늦어", "출동 지연",
    "의원", "발의", "조례", "시의회", "국정감사",
    "보험", "공제", "할인",
    "훈련", "을지연습", "모의", "시연회",
)


# 제목에서만 검사하는 패턴. 요약에 "의원이 지적" 류가 붙은 실제 화재 기사가
# 오탐으로 걸렸다(가양동 모자 사망 화재). 기사 주제는 제목이 결정하므로 이 셋은 제목만 본다.
TITLE_ONLY_PATTERNS = ("의원", "훈련", "노동부")


def excluded_by(title: str, description: str, patterns) -> Optional[str]:
    """제외 패턴이 걸리면 그 패턴을 돌려준다. 없으면 None.
    TITLE_ONLY_PATTERNS는 제목에서만, 나머지는 제목+요약에서 검사한다."""
    text = f"{title} {description}"
    for p in patterns:
        if p in (title if p in TITLE_ONLY_PATTERNS else text):
            return p
    return None


def _source_of(url: str) -> str:
    """발행처 표기용 netloc. www. 접두사는 뗀다."""
    netloc = urlparse(url or "").netloc
    return netloc[4:] if netloc.startswith("www.") else netloc


def _same_incident(a: Dict[str, Any], b: Dict[str, Any], window_hours: int) -> bool:
    """같은 사건인가: 지역이 같고 발행 시각 차이가 window 미만.
    동이 양쪽 다 있으면 동으로, 한쪽이라도 없으면 구로 비교한다."""
    if a.get("dong") and b.get("dong"):
        same_place = a["dong"] == b["dong"]
    else:
        same_place = bool(a.get("district")) and a.get("district") == b.get("district")
    if not same_place:
        return False
    gap = abs((a["_pub_dt"] - b["_pub_dt"]).total_seconds()) / 3600.0
    return gap < window_hours


def cluster_incidents(items: List[Dict[str, Any]],
                      window_hours: int = DEFAULT_DUP_WINDOW_HOURS) -> List[Dict[str, Any]]:
    """같은 화재를 다룬 매체별 보도를 한 건으로 묶는다.

    고정 시간버킷을 쓰면 한 화재가 버킷 경계에서 갈라진다(측정: 강서 화재 1건이 4개로 분할).
    그래서 '지역이 같고 시차가 window 미만'인 기사끼리 짝지어 전이적으로 합친다.
    각 dict에 _pub_dt(datetime)가 있어야 한다. 지역이 전혀 없는 기사는 묶지 않는다.
    대표는 그룹에서 가장 이른 기사(첫 보도)."""
    placed = [it for it in items if it.get("dong") or it.get("district")]
    ungrouped = [it for it in items if not (it.get("dong") or it.get("district"))]

    # union-find: 시간순으로 훑으며 같은 사건이면 합친다.
    placed.sort(key=lambda m: m["_pub_dt"])
    parent = list(range(len(placed)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(placed)):
        for j in range(i + 1, len(placed)):
            # 시간순 정렬이라 window를 넘어서면 뒤쪽은 볼 필요가 없다.
            if (placed[j]["_pub_dt"] - placed[i]["_pub_dt"]).total_seconds() / 3600.0 >= window_hours:
                break
            if _same_incident(placed[i], placed[j], window_hours):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: Dict[int, List[Dict[str, Any]]] = {}
    for i, it in enumerate(placed):
        groups.setdefault(find(i), []).append(it)

    out: List[Dict[str, Any]] = []
    for members in groups.values():
        members.sort(key=lambda m: m["_pub_dt"])
        rep = members[0]
        rep["dup_count"] = len(members)
        rep["dup_sources"] = [m["source"] for m in members[1:]]
        out.append(rep)
    for it in ungrouped:
        it["dup_count"] = 1
        it["dup_sources"] = []
        out.append(it)
    # 원래 순서(최신순)를 유지한다.
    out.sort(key=lambda m: m["_pub_dt"], reverse=True)
    return out


def fetch_news(location: str = DEFAULT_LOCATION, keyword: str = DEFAULT_KEYWORD,
               display: int = DEFAULT_DISPLAY, sort: str = DEFAULT_SORT,
               max_age_hours: int = DEFAULT_MAX_AGE_HOURS,
               max_items: int = DEFAULT_MAX_ITEMS,
               dup_window_hours: int = DEFAULT_DUP_WINDOW_HOURS,
               exclude_patterns=EXCLUDE_PATTERNS,
               dropped: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """사건성 기사만 받아 제외 패턴/신선도/중복을 거른 뒤 패널 항목 형태로 반환한다.
    dropped 리스트를 주면 제외된 기사와 발동 패턴을 기록한다."""
    if collector is None:
        raise NewsApiError(COLLECTOR_MISSING_MSG)
    result = collector.collect_fire_news(
        location=location, keyword=keyword, display=display, sort=sort,
        include_raw=True, incident_only=True,
    )
    now = datetime.now(KST)
    items: List[Dict[str, Any]] = []
    seen = set()
    for a in result["articles"]:
        # 수집기 반환 직후, 신선도 창보다 먼저 거른다.
        hit = excluded_by(a.get("title", ""), a.get("description", ""), exclude_patterns)
        if hit:
            if dropped is not None:
                dropped.append({"title": a.get("title", ""), "pattern": hit,
                                "published_at": a.get("published_at"), "url": a.get("url")})
            continue
        published = a.get("published_at")
        if not published:
            continue
        published_dt = datetime.fromisoformat(published)
        age_hours = (now - published_dt).total_seconds() / 3600.0
        if not 0 <= age_hours <= max_age_hours:
            continue
        url = a.get("url") or ""
        # url이 없으면 링크도 중복 판정도 불가능하다. 패널에 올리지 않는다.
        if not url or url in seen:
            continue
        seen.add(url)
        title, desc = a.get("title", ""), a.get("description", "")
        loc = extract_location(title, desc)
        # 좌표는 사고 지점으로 판정된 기사에만 붙인다. 라벨뿐인 구에 거리를 붙이면 오도한다.
        coords = district_coords(loc["district"]) if loc["is_incident_site"] else None
        items.append({
            "title": title,
            "url": url,
            "summary": desc,
            "source": _source_of(url),
            # 패널 meta 줄은 좁다. ISO 문자열 대신 KST 기준 MM-DD HH:MM으로 줄인다.
            "published_at": published_dt.astimezone(KST).strftime("%m-%d %H:%M"),
            "district": loc["district"],
            "dong": loc["dong"],
            "is_incident_site": loc["is_incident_site"],
            "loc_rule": loc["rule"],
            "lat": coords[0] if coords else None,
            "lon": coords[1] if coords else None,
            "_pub_dt": published_dt,
        })
    # 같은 사건의 매체별 중복 보도를 묶은 뒤에 잘라야 패널이 한 사건으로 안 찬다.
    items = cluster_incidents(items, dup_window_hours)
    for it in items:
        it.pop("_pub_dt", None)
    return items[:max_items]


def load_fixture(path: str) -> List[Dict[str, Any]]:
    """저장해 둔 덤프에서 같은 형태의 항목 리스트를 읽는다."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"뉴스 fixture 파일이 없습니다: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"뉴스 fixture 형식이 리스트가 아닙니다: {p}")
    return data


def dump_fixture(path: str, **fetch_kwargs) -> List[Dict[str, Any]]:
    """한 번 수집해 JSON으로 저장한다(데모 재현용)."""
    items = fetch_news(**fetch_kwargs)
    Path(path).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return items


def main():
    ap = argparse.ArgumentParser(description="Naver 뉴스 수집 래퍼 / fixture 생성")
    ap.add_argument("--dump", help="이 경로에 fixture JSON을 저장한다. 생략하면 화면 출력만")
    ap.add_argument("--location", default=DEFAULT_LOCATION)
    ap.add_argument("--keyword", default=DEFAULT_KEYWORD)
    ap.add_argument("--display", type=int, default=DEFAULT_DISPLAY)
    ap.add_argument("--sort", default=DEFAULT_SORT, choices=["date", "sim"])
    ap.add_argument("--max-age-hours", type=int, default=DEFAULT_MAX_AGE_HOURS)
    ap.add_argument("--max-items", type=int, default=DEFAULT_MAX_ITEMS)
    ap.add_argument("--dup-window-hours", "--news-dup-window-hours", type=int,
                    default=DEFAULT_DUP_WINDOW_HOURS, dest="dup_window_hours",
                    help="같은 사건으로 묶을 시간 창(시간)")
    ap.add_argument("--news-exclude", default="",
                    help="제외 패턴을 쉼표구분으로 완전히 대체한다. 비우면 기본 목록 사용")
    ap.add_argument("--news-exclude-off", action="store_true",
                    help="제외 필터를 끈다")
    ap.add_argument("--report", action="store_true",
                    help="제외된 기사와 발동 패턴을 함께 출력한다")
    args = ap.parse_args()

    if args.news_exclude_off:
        patterns = ()
    elif args.news_exclude:
        patterns = tuple(p.strip() for p in args.news_exclude.split(",") if p.strip())
    else:
        patterns = EXCLUDE_PATTERNS
    dropped: List[Dict[str, Any]] = []
    kwargs = dict(location=args.location, keyword=args.keyword, display=args.display,
                  sort=args.sort, max_age_hours=args.max_age_hours, max_items=args.max_items,
                  dup_window_hours=args.dup_window_hours,
                  exclude_patterns=patterns, dropped=dropped)
    items = dump_fixture(args.dump, **kwargs) if args.dump else fetch_news(**kwargs)

    print("수집 %d건 (location=%s keyword=%s sort=%s display=%d, 최근 %d시간)"
          % (len(items), args.location, args.keyword, args.sort, args.display, args.max_age_hours))
    for i, it in enumerate(items, 1):
        print("  %d. %s" % (i, it["title"]))
        print("     %s | %s" % (it["source"], it["published_at"]))
        print("     %s" % it["url"])
    if args.report:
        print("\n제외 %d건 (패턴 %d개 적용)" % (len(dropped), len(patterns)))
        from collections import Counter
        for pat, n in Counter(d["pattern"] for d in dropped).most_common():
            print("  [%s] %d건" % (pat, n))
        print()
        for d in dropped:
            print("  (%s) %s" % (d["pattern"], d["title"]))
    if args.dump:
        print("저장: %s" % args.dump)


if __name__ == "__main__":
    main()
