#!/usr/bin/env python3
"""
센서 통합 테스트 스크립트

순방향(Push) + 역방향(Query) 플로우 테스트
"""

import os
import sys
from pathlib import Path
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # 저장소 루트

import pytest

from sensor_client import SensorAPIClient
from sensor_context import get_sensor_summary_text
from rag_core import MultimodalAnswerGenerator

SAMPLE_JSONL = Path(__file__).resolve().parent.parent / "sensor_data" / "sample.jsonl"


def test_sensor_encoder():
    """센서 jsonl 재생 + 요약 텍스트 (sensor_encoder 제거 후 현재 경로)"""
    print("\n" + "="*80)
    print("TEST 1: Sensor Encoder")
    print("="*80)

    client = SensorAPIClient(source="jsonl", jsonl_path=str(SAMPLE_JSONL))
    client.seek(client.find_anomaly_index())
    sensor_json = client.get_sensor_data()

    print(f"Sensor ID: {sensor_json['id']}")
    print(f"Device ID: {sensor_json['metadata']['sensor']['device_id']}")
    print(f"Anomaly: {sensor_json['metadata']['anomaly_flag']}")
    assert sensor_json["metadata"]["anomaly_flag"] is True

    summary = get_sensor_summary_text(sensor_json)
    print(f"\n센서 요약:\n{summary}")
    assert "PM2.5" in summary
    assert "MQ131_O3_ppb" not in summary   # 동작하지 않는 채널은 요약에서 제외

    return True


def test_sensor_api():
    """센서 API 클라이언트 테스트"""
    print("\n" + "="*80)
    print("TEST 2: Sensor API Client")
    print("="*80)

    client = SensorAPIClient(source="jsonl", jsonl_path=str(SAMPLE_JSONL))
    assert client.row_count() > 1

    first = client.get_sensor_data()
    second = client.get_sensor_data()
    print(f"✅ Fetched sensor data: {first['id']} -> {second['id']}")
    print(f"   Device: {first['metadata']['sensor']['device_id']}")
    print(f"   PM2.5 samples: {len(first['data']['PM2.5'])}")
    assert first["id"] != second["id"]
    assert len(first["data"]["PM2.5"]) == first["window"]["size"]

    client.seek(0)
    assert client.get_sensor_data()["id"] == first["id"]

    return True


MOCK_RAG_RESULTS = [
    {
        "entity": {
            "doc_id": "manual_fire_during_001",
            "title": "화재 발생 시 행동요령 - 초기 대응",
            "content": "불이 난 것을 발견하면 '불이야!'라고 소리치거나 비상벨을 눌러 주변에 알립니다. 불길이 천장까지 닿지 않은 작은 불이라면 소화기나 물양동이 등을 활용하여 신속히 끄도록 합니다. 소화기 사용법: 안전핀을 뽑고, 호스를 불쪽으로 향하게 한 후, 손잡이를 움켜쥐고, 빗자루로 쓸듯이 뿌립니다.",
            "source": "국민재난안전포털",
            "date": "20250101",
            "topic": "fire"
        },
        "distance": 0.92
    },
    {
        "entity": {
            "doc_id": "manual_fire_during_002",
            "title": "화재 발생 시 행동요령 - 대피",
            "content": "불길이 커져서 대피해야 할 경우 젖은 수건 또는 담요를 활용하여 계단을 통해 밖으로 대피합니다. 대피할 때는 엘리베이터를 절대 이용하지 않고 계단을 통하여 지상으로 안전하게 대피합니다. 안전하게 대피한 후 119에 신고합니다.",
            "source": "국민재난안전포털",
            "date": "20250101",
            "topic": "fire"
        },
        "distance": 0.88
    },
    {
        "entity": {
            "doc_id": "txt_소화기 사용법",
            "title": "소화기 사용법",
            "content": "소화기 사용 순서: 1. 안전핀을 뽑습니다. 2. 노즐을 불이 난 곳으로 향하게 합니다. 3. 손잡이를 세게 움켜쥡니다. 4. 불의 아랫부분을 향해 빗자루로 쓸듯이 골고루 뿌립니다. 주의: 바람을 등지고 사용하며, 소화기는 15~20초 정도 사용 가능합니다.",
            "source": "소방청 화재사례집",
            "date": "20250101",
            "topic": "fire"
        },
        "distance": 0.85
    }
]


def test_sensor_handler_with_mock():
    """센서 핸들러 테스트 (Mock Generator)"""
    pytest.skip("SensorHandler 는 현재 코드베이스에 없음 (sensor_handler 모듈 제거됨)")
    print("\n" + "="*80)
    print("TEST 3: Sensor Handler (Mock Generator)")
    print("="*80)
    
    try:
        class MockSearcher:
            def search_by_text(self, query, top_k=5, **kwargs):
                print(f"  [MockSearcher] query='{query[:30]}...', topic={kwargs.get('topic', 'N/A')}, returning {len(MOCK_RAG_RESULTS)} results")
                return MOCK_RAG_RESULTS[:top_k]
        
        class MockGenerator:
            def generate_with_sensor(self, query, sensor_data, sensor_summary, rag_results):
                return f"[Mock Response] Query: {query[:50]}...\n센서 요약 길이: {len(sensor_summary)} chars\nRAG 결과: {len(rag_results)} items"
        
        handler = SensorHandler(
            searcher=MockSearcher(),
            generator=MockGenerator(),
            device='cpu'
        )
        
        client = SensorAPIClient(use_mock=True)
        sensor_json = client.get_mock_sensor_data()
        
        print("\n[순방향 테스트]")
        result_push = handler.handle_push(sensor_json)
        print(f"Action: {result_push['action']}")
        print(f"Disaster Type: {result_push.get('disaster_type', 'N/A')}")
        print(f"Message: {result_push.get('message', 'N/A')[:200]}...")
        
        print("\n[역방향 테스트]")
        result_query = handler.handle_query("현재 온도는 어때?", "dev_07")
        print(f"Action: {result_query['action']}")
        print(f"Message: {result_query['message'][:200]}...")
        
        return True
    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def _secret(name):
    """config/secrets.yaml 의 키 값. 파일이 없으면 빈 문자열 (키 없는 클론/CI 에서 건너뛰기용)."""
    import secrets_loader
    if not secrets_loader.DEFAULT_SECRETS_PATH.is_file():
        return ""
    return secrets_loader.get(name)


def _check_openai_key():
    """OpenAI API 키 확인 (config/secrets.yaml)"""
    return bool(_secret("openai_api_key"))


def test_multimodal_answer_generator():
    """MultimodalAnswerGenerator 테스트 (실제 LLM 호출)"""
    print("\n" + "="*80)
    print("TEST 4: MultimodalAnswerGenerator (Optional - requires API key)")
    print("="*80)

    if not _check_openai_key() and not _secret("anthropic_api_key"):
        pytest.skip("config/secrets.yaml 에 openai_api_key / anthropic_api_key 없음")

    llm = "openai" if _check_openai_key() else "anthropic"
    generator = MultimodalAnswerGenerator(llm=llm)

    client = SensorAPIClient(source="jsonl", jsonl_path=str(SAMPLE_JSONL))
    client.seek(client.find_anomaly_index())
    sensor_json = client.get_sensor_data()
    sensor_summary = get_sensor_summary_text(sensor_json)

    response = generator.generate_with_sensor(
        query="현재 화재 징후가 감지되었습니다. 어떻게 해야 하나요?",
        sensor_data=sensor_json,
        sensor_summary=sensor_summary,
        rag_results=MOCK_RAG_RESULTS
    )

    print(f"✅ LLM Response:\n{response[:300]}...")
    assert response.strip()

    return True


def main():
    """전체 테스트 실행"""
    print("\n" + "="*80)
    print("IoT Sensor Integration Tests")
    print("="*80)
    
    results = {
        "Sensor Encoder": test_sensor_encoder(),
        "Sensor API Client": test_sensor_api(),
        "Sensor Handler (Mock)": test_sensor_handler_with_mock(),
        "MultimodalAnswerGenerator": test_multimodal_answer_generator()
    }
    
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    total_passed = sum(results.values())
    total_tests = len(results)
    
    print(f"\nTotal: {total_passed}/{total_tests} passed")
    
    if total_passed == total_tests:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print("\n⚠️  Some tests failed")
        return 1


if __name__ == "__main__":
    exit(main())
