#!/usr/bin/env python3
"""
Social Data 통합 테스트 스크립트

순방향(Push) + 역방향(Query) 플로우 테스트
"""

import os
import sys
from pathlib import Path
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # 저장소 루트

import pytest

from social_api import SocialAPIClient
from social_handler import SocialHandler

SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / "collection_snapshots"
SAMPLE_SNAPSHOT = "collection_sample_synthetic.json"

COLLECT_KEYS = {"metadata", "reports", "incidents"}
REPORT_KEYS = {"news", "sns", "disaster"}
INCIDENT_KEYS = {"incident_type", "location_text", "source", "summary",
                 "confidence", "latitude", "longitude"}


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
            "doc_id": "txt_화재경보시 행동요령",
            "title": "화재경보시 행동요령",
            "content": "화재 경보가 울리면 당황하지 말고 침착하게 대응합니다. 1. 현재 위치에서 가장 가까운 비상구를 확인합니다. 2. 연기가 있으면 젖은 수건으로 코와 입을 막고 낮은 자세로 이동합니다. 3. 문을 열기 전 손등으로 온도를 확인합니다.",
            "source": "소방청 화재사례집",
            "date": "20250101",
            "topic": "fire"
        },
        "distance": 0.85
    }
]


def test_social_api():
    """Social API 클라이언트 테스트"""
    print("\n" + "="*80)
    print("TEST 1: Social API Client")
    print("="*80)
    
    mock_client = SocialAPIClient(source="mock")
    snap_client = SocialAPIClient(source="snapshot", snapshot_dir=str(SNAPSHOT_DIR),
                                  pin_filename=SAMPLE_SNAPSHOT)

    for name, data in [("mock", mock_client.get_social_data(location="신촌")),
                       ("snapshot", snap_client.get_social_data())]:
        print(f"✅ [{name}] keys: {sorted(data)}")
        print(f"   reports: {sorted(data['reports'])} | incidents: {len(data['incidents'])}")
        assert COLLECT_KEYS <= set(data)
        assert REPORT_KEYS <= set(data["reports"])
        assert data["incidents"]
        for inc in data["incidents"]:
            assert set(inc) == INCIDENT_KEYS   # title/url/timestamp 없음

    assert mock_client.get_social_data(location="신촌")["metadata"]["location"] == "신촌"
    assert set(mock_client.get_mock_social_data()) == set(mock_client.get_social_data())

    return True


def test_social_handler_with_mock():
    """Social Handler 테스트 (Mock Generator)"""
    print("\n" + "="*80)
    print("TEST 2: Social Handler (Mock Generator)")
    print("="*80)
    
    class MockSearcher:
        def search_by_text(self, query, top_k=5, **kwargs):
            print(f"  [MockSearcher] query='{query[:30]}...', returning {len(MOCK_RAG_RESULTS)} results")
            return MOCK_RAG_RESULTS[:top_k]
    
    class MockGenerator:
        def generate_with_social(self, query, social_data, social_summary, rag_results):
            return f"[Mock Response]\nQuery: {query[:50]}...\nSNS 요약 길이: {len(social_summary)} chars\nRAG 결과: {len(rag_results)} items"
    
    handler = SocialHandler(
        searcher=MockSearcher(),
        generator=MockGenerator()
    )
    
    client = SocialAPIClient(use_mock=True)
    social_json = client.get_mock_social_data()
    
    print("\n[순방향 테스트 - Push]")
    result_push = handler.handle_push(social_json)
    print(f"Action: {result_push['action']}")
    print(f"Detected Keywords: {result_push.get('detected_keywords', [])}")
    print(f"Message: {result_push.get('message', 'N/A')[:200]}...")
    
    print("\n[역방향 테스트 - Query]")
    result_query = handler.handle_query("화재 관련 SNS 반응은?", keyword="화재")
    print(f"Action: {result_query['action']}")
    print(f"Message: {result_query['message'][:200]}...")
    
    return True


def test_social_summary():
    """Social Summary 생성 테스트"""
    print("\n" + "="*80)
    print("TEST 3: Social Summary Generation")
    print("="*80)
    
    from social_handler import SocialHandler
    
    client = SocialAPIClient(use_mock=True)
    social_json = client.get_mock_social_data()
    
    class MockSearcher:
        def search_by_text(self, query, top_k=5, **kwargs):
            return MOCK_RAG_RESULTS[:top_k]
    
    class MockGenerator:
        def generate_with_social(self, query, social_data, social_summary, rag_results):
            return f"[Mock] RAG 결과: {len(rag_results)} items"
    
    handler = SocialHandler(
        searcher=MockSearcher(),
        generator=MockGenerator()
    )
    
    summary = handler.get_social_summary(social_json)
    print(f"✅ Social Summary:\n{summary}")
    
    return True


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
    print("TEST 4: MultimodalAnswerGenerator with Social (Optional)")
    print("="*80)
    
    if not _check_openai_key() and not _secret("anthropic_api_key"):
        pytest.skip("config/secrets.yaml 에 openai_api_key / anthropic_api_key 없음")
    
    from rag_core import MultimodalAnswerGenerator
    
    llm = "openai" if _check_openai_key() else "anthropic"
    generator = MultimodalAnswerGenerator(llm=llm)
    
    client = SocialAPIClient(use_mock=True)
    social_json = client.get_mock_social_data()
    
    from social_handler import SocialHandler
    
    class MockSearcher:
        def search_by_text(self, query, top_k=5, **kwargs):
            return MOCK_RAG_RESULTS[:top_k]
    
    class MockGenerator:
        def generate_with_social(self, query, social_data, social_summary, rag_results):
            return f"[Mock] RAG: {len(rag_results)} items"
    
    handler = SocialHandler(
        searcher=MockSearcher(),
        generator=MockGenerator()
    )
    
    social_summary = handler.get_social_summary(social_json)
    
    response = generator.generate_with_social(
        query="SNS에서 화재 관련 게시물이 급증했습니다. 현황과 대응 방법은?",
        social_data=social_json,
        social_summary=social_summary,
        rag_results=MOCK_RAG_RESULTS
    )
    
    print(f"✅ LLM Response:\n{response[:500]}...")
    
    return True


def main():
    """전체 테스트 실행"""
    print("\n" + "="*80)
    print("Social Data Integration Tests")
    print("="*80)
    
    results = {
        "Social API Client": test_social_api(),
        "Social Handler (Mock)": test_social_handler_with_mock(),
        "Social Summary": test_social_summary(),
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
