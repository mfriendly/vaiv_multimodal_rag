#!/usr/bin/env python3
"""IoT 센서 데이터 클라이언트.

source="jsonl": TESTBED jsonl 윈도우 순차 재생 (개발/데모, 실제 15채널 스키마)
source="endpoint": IoT 측 FastAPI pull (POST /sensor/latest)
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import requests

logger = logging.getLogger(__name__)


class SensorAPIClient:
    def __init__(self, source: str = "jsonl", base_url: Optional[str] = None,
                 jsonl_path: Optional[str] = None, device_id: Optional[str] = None,
                 start_index: int = 0, window: int = 60):
        self.source = source
        self.base_url = base_url
        self.device_id = device_id
        self.window = window
        self._lines = []
        self._cursor = start_index
        if source == "jsonl":
            assert jsonl_path, "jsonl_path required for source='jsonl'"
            self._lines = [l for l in Path(jsonl_path).read_text().splitlines() if l.strip()]

    def get_sensor_data(self, device_id: Optional[str] = None) -> Dict[str, Any]:
        if self.source == "endpoint":
            try:
                resp = requests.post(
                    f"{self.base_url}/sensor/latest",
                    json={"device_id": device_id or self.device_id, "window": self.window},
                    timeout=(5, 10),
                )
                resp.raise_for_status()
                return resp.json()
            except requests.exceptions.RequestException as e:
                logger.warning(f"Sensor endpoint unreachable ({self.base_url}): {e}")
                return None
        line = self._lines[self._cursor % len(self._lines)]
        self._cursor += 1
        return json.loads(line)

    def find_anomaly_index(self) -> int:
        if not self._lines:
            return 0
        for i, l in enumerate(self._lines):
            if json.loads(l).get("metadata", {}).get("anomaly_flag"):
                return i
        return 0

    def seek(self, index: int):
        self._cursor = index

    def row_count(self) -> int:
        """jsonl 리플레이 행 수. endpoint 모드에서는 0."""
        return len(self._lines)


if __name__ == "__main__":
    import sys
    path = sys.argv[1]
    c = SensorAPIClient(source="jsonl", jsonl_path=path)
    idx = c.find_anomaly_index()
    c.seek(idx)
    d = c.get_sensor_data()
    print(f"anomaly at index {idx}: id={d['id']} event_id={d['event_id']} "
          f"flag={d['metadata']['anomaly_flag']} type={d['metadata']['disaster_type']['main_tag']}")
