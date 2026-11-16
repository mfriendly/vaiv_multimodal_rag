#!/usr/bin/env python3
"""SNS/재난 정보 수집 클라이언트 (레터랩 /collect/run).

source="endpoint": POST {base_url}/collect/run -> data{metadata, reports{news,sns,disaster}, incidents[]}
source="mock":     로컬 mock (개발/오프라인)

/collect/run은 호출마다 실시간 크롤링+LLM 보고서 생성 -> 응답 15초~1분.
구버전 호환: use_mock=True -> source="mock"; get_social_data(keyword=...) 인자는 무시.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

import requests

logger = logging.getLogger(__name__)

logger = logging.getLogger(__name__)

MOCK_COLLECT_DATA = {
    "metadata": {"location": "대한민국", "scenario_time": None, "incident_count": 2},
    "reports": {
        "news": "최근 전국에서 화재 및 산불 관련 뉴스가 다수 보고되었습니다.",
        "sns": "SNS에서 화재 관련 게시물과 시민 제보가 증가하고 있습니다.",
        "disaster": "기상청 건조주의보가 다수 지역에 발효 중이며 산불 위험이 높습니다.",
    },
    "incidents": [
        {"incident_type": "화재", "location_text": "서울 강남구", "source": "NEWS",
         "summary": "건물 화재 발생, 소방 출동.", "confidence": 0.85,
         "latitude": 37.5172, "longitude": 127.0473},
        {"incident_type": "산불", "location_text": "강원 춘천시", "source": "DISASTER",
         "summary": "산불 발생, 습도 24%.", "confidence": 0.8,
         "latitude": 37.8813, "longitude": 127.7298},
    ],
}

# 구버전 호환 (sensor_context 등이 import). 새 /collect/run 포맷으로 통일.
MOCK_SOCIAL_DATA = MOCK_COLLECT_DATA


class SocialAPIClient:
    def __init__(self, source: str = "mock", base_url: str = "http://localhost:8001",
                 location: str = "대한민국", timeout: int = 120,
                 scenario_time: Optional[str] = None, save_json: bool = False,
                 snapshot_dir: Optional[str] = None, use_mock: Optional[bool] = None,
                 pin_filename: Optional[str] = None):
        if use_mock is True:
            source = "mock"
        self.source = source
        self.base_url = base_url
        self.location = location
        self.timeout = timeout
        self.scenario_time = scenario_time
        self.save_json = save_json
        if source == "snapshot":
            assert snapshot_dir, "snapshot_dir required for source='snapshot'"
            if pin_filename:
                # 고정 모드: 커서를 진행시키지 않고 항상 같은 파일을 낸다 (데모 재현성).
                pinned = Path(snapshot_dir) / pin_filename
                if not pinned.is_file():
                    raise ValueError(f"고정할 스냅샷이 없습니다: {pinned}")
                self._snapshots = [pinned]
            else:
                self._snapshots = sorted(Path(snapshot_dir).glob("collection_*.json"))
                assert self._snapshots, f"no collection_*.json in {snapshot_dir}"
            self._cursor = 0

    def get_social_data(self, location: Optional[str] = None,
                        scenario_time: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        if self.source == "endpoint":
            try:
                resp = requests.post(
                    f"{self.base_url}/collect/run",
                    json={"location": location or self.location,
                          "scenario_time": scenario_time or self.scenario_time,
                          "save_json": self.save_json},
                    timeout=(5, self.timeout),
                )
                resp.raise_for_status()
                return resp.json()["data"]
            except requests.exceptions.RequestException as e:
                logger.warning(f"SNS endpoint unreachable ({self.base_url}): {e}")
                return None
        if self.source == "snapshot":
            path = self._snapshots[self._cursor % len(self._snapshots)]
            self._cursor += 1
            return json.loads(path.read_text())
        d = json.loads(json.dumps(MOCK_COLLECT_DATA))
        d["metadata"]["location"] = location or self.location
        return d

    def get_mock_social_data(self, keyword: str = "화재") -> Dict[str, Any]:
        return json.loads(json.dumps(MOCK_COLLECT_DATA))


if __name__ == "__main__":
    c = SocialAPIClient(source="mock")
    d = c.get_social_data(location="신촌")
    print("reports:", list(d["reports"].keys()), "| incidents:", len(d["incidents"]))
