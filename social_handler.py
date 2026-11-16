#!/usr/bin/env python3
"""
Social Media 이벤트 핸들러

순방향: SNS 모니터링 → 재난 키워드 감지 → RAG
역방향: 사용자 쿼리 → SNS 조회 → RAG
"""

import logging
from typing import Dict, Any, List, Optional
from social_api import SocialAPIClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


DISASTER_KEYWORDS = ["화재", "산불", "폭발", "지진", "홍수", "태풍", "사고", "붕괴"]


def summarize_collect(data: Dict[str, Any]) -> str:
    """레터랩 /collect/run 응답(reports + incidents)을 LLM 컨텍스트 텍스트로 요약."""
    reports = data.get("reports", {})
    incidents = data.get("incidents", [])
    meta = data.get("metadata", {})
    parts = []
    if meta.get("location"):
        parts.append(f"수집 지역: {meta['location']}")
    if reports.get("sns"):
        parts.append(f"\n[SNS 분석]\n{reports['sns'][:600]}")
    if reports.get("news"):
        parts.append(f"\n[뉴스 요약]\n{reports['news'][:600]}")
    if incidents:
        parts.append(f"\n[감지된 사건 {len(incidents)}건]")
        for inc in incidents[:5]:
            parts.append(f"- {inc.get('incident_type','')} @ {inc.get('location_text','')}: "
                         f"{inc.get('summary','')} (신뢰도 {inc.get('confidence','')})")
    return "\n".join(parts)


class SocialHandler:
    """순방향/역방향 Social Data 처리"""
    
    def __init__(
        self,
        searcher,
        generator,
        social_api_client: Optional[SocialAPIClient] = None
    ):
        """
        초기화
        
        Args:
            searcher: MultimodalSearcher 인스턴스
            generator: AnswerGenerator 인스턴스 (generate_with_social 메서드 필요)
            social_api_client: SocialAPIClient 인스턴스 (None이면 자동 생성)
        """
        self.searcher = searcher
        self.generator = generator
        
        if social_api_client is None:
            self.social_api_client = SocialAPIClient(use_mock=True)
        else:
            self.social_api_client = social_api_client
        
        logger.info("✅ SocialHandler initialized")
    
    def handle_push(self, social_json: Dict[str, Any]) -> Dict[str, Any]:
        """
        순방향: SNS 모니터링 데이터 처리 (Push)
        
        주기적으로 SNS를 크롤링하여 재난 키워드가 감지되면 호출
        
        Args:
            social_json: SNS 모니터링 결과 JSON
        
        Returns:
            {
                "action": "alert" | "skip",
                "detected_keywords": list,
                "summary": str,
                "message": str
            }
        """
        logger.info(f"Processing social push event: {social_json.get('keyword', 'unknown')}")
        
        detected_keywords = self._detect_disaster_keywords(social_json)
        
        if not detected_keywords:
            logger.info("No disaster keywords detected, skipping")
            return {"action": "skip", "message": "재난 관련 키워드 미감지"}
        
        logger.info(f"Disaster keywords detected: {detected_keywords}")
        
        primary_keyword = detected_keywords[0]
        query = f"{primary_keyword} 발생 시 대응 방법"
        rag_results = self.searcher.search_by_text(query, top_k=5)
        
        social_summary = self.get_social_summary(social_json)
        
        response = self._process_common(
            social_json=social_json,
            query=f"SNS에서 {primary_keyword} 관련 게시물이 감지되었습니다. 현황과 대응 방법을 안내해주세요.",
            rag_results=rag_results
        )
        
        return {
            "action": "alert",
            "detected_keywords": detected_keywords,
            "summary": social_summary,
            "message": response
        }
    
    def handle_query(
        self,
        user_query: str,
        keyword: str = "화재",
        platform: str = "all"
    ) -> Dict[str, Any]:
        """
        역방향: 사용자 질문 + SNS 조회 (Pull)
        
        Args:
            user_query: 사용자 질문 (예: "화재 관련 SNS 반응은?")
            keyword: SNS 검색 키워드
            platform: "youtube", "threads", "all"
        
        Returns:
            {
                "action": "response",
                "message": str,
                "social_summary": str,
                "social_data": dict
            }
        """
        logger.info(f"Processing social query: {user_query} (keyword={keyword})")
        
        social_json = self.social_api_client.get_social_data(
            keyword=keyword,
            platform=platform
        )
        
        rag_results = self.searcher.search_by_text(user_query, top_k=5)
        
        social_summary = self.get_social_summary(social_json)
        
        response = self._process_common(
            social_json=social_json,
            query=user_query,
            rag_results=rag_results
        )
        
        return {
            "action": "response",
            "message": response,
            "social_summary": social_summary,
            "social_data": social_json
        }
    
    def _detect_disaster_keywords(self, social_json: Dict[str, Any]) -> List[str]:
        """SNS 데이터에서 재난 키워드 감지"""
        detected = set()
        
        for video in social_json.get("youtube", {}).get("videos", []):
            title = video.get("title", "")
            for kw in DISASTER_KEYWORDS:
                if kw in title:
                    detected.add(kw)
        
        for post in social_json.get("threads", {}).get("posts", []):
            text = post.get("text", "")
            for kw in DISASTER_KEYWORDS:
                if kw in text:
                    detected.add(kw)
        
        metadata_kw = social_json.get("metadata", {}).get("disaster_keywords_detected", [])
        detected.update(metadata_kw)
        
        return list(detected)
    
    def get_social_summary(self, social_json: Dict[str, Any]) -> str:
        """SNS 데이터를 텍스트 요약으로 변환"""
        summary_parts = []
        
        summary_parts.append(f"검색 키워드: {social_json.get('keyword', 'N/A')}")
        summary_parts.append(f"조회 시간: {social_json.get('query_timestamp', 'N/A')}")
        
        youtube = social_json.get("youtube", {})
        if youtube.get("total_results", 0) > 0:
            summary_parts.append(f"\n[YouTube 검색 결과: {youtube['total_results']}개]")
            for video in youtube.get("videos", [])[:3]:
                summary_parts.append(f"- {video.get('title', 'N/A')} (조회수: {video.get('views', 'N/A')})")
        
        threads = social_json.get("threads", {})
        if threads.get("total_results", 0) > 0:
            summary_parts.append(f"\n[Threads 게시물: {threads['total_results']}개]")
            for post in threads.get("posts", [])[:3]:
                text = post.get("text", "")[:100]
                summary_parts.append(f"- {text}...")
        
        metadata = social_json.get("metadata", {})
        if metadata.get("disaster_keywords_detected"):
            summary_parts.append(f"\n감지된 재난 키워드: {', '.join(metadata['disaster_keywords_detected'])}")
        if metadata.get("urgency"):
            summary_parts.append(f"긴급도: {metadata['urgency']}")
        
        return "\n".join(summary_parts)
    
    def _process_common(
        self,
        social_json: Dict[str, Any],
        query: str,
        rag_results: List[Dict[str, Any]]
    ) -> str:
        """공통 처리: SNS 요약 + RAG + LLM"""
        social_summary = self.get_social_summary(social_json)
        
        if hasattr(self.generator, 'generate_with_social'):
            response = self.generator.generate_with_social(
                query=query,
                social_data=social_json,
                social_summary=social_summary,
                rag_results=rag_results
            )
        else:
            response = self.generator.generate(
                query=f"{query}\n\n[SNS 현황]\n{social_summary}",
                results=rag_results
            )
        
        return response


if __name__ == "__main__":
    MOCK_RAG_RESULTS = [
        {"entity": {"doc_id": "manual_fire_during_001", "title": "화재 발생 시 행동요령 - 초기 대응", "content": "불이 난 것을 발견하면 '불이야!'라고 소리치거나 비상벨을 눌러 주변에 알립니다. 소화기 사용법: 안전핀을 뽑고, 호스를 불쪽으로 향하게 합니다.", "source": "국민재난안전포털"}, "distance": 0.92},
        {"entity": {"doc_id": "txt_화재경보시 행동요령", "title": "화재경보시 행동요령", "content": "화재 경보가 울리면 당황하지 말고 침착하게 대응합니다. 현재 위치에서 가장 가까운 비상구를 확인합니다.", "source": "소방청 화재사례집"}, "distance": 0.85},
    ]
    
    class MockSearcher:
        def search_by_text(self, query, top_k=5, **kwargs):
            print(f"  [MockSearcher] query='{query[:30]}...', returning {len(MOCK_RAG_RESULTS)} results")
            return MOCK_RAG_RESULTS[:top_k]
    
    class MockGenerator:
        def generate_with_social(self, query, social_data, social_summary, rag_results):
            return f"[Mock Response] Query: {query[:50]}...\nSNS 요약 길이: {len(social_summary)} chars\nRAG 결과: {len(rag_results)} items"
    
    handler = SocialHandler(
        searcher=MockSearcher(),
        generator=MockGenerator()
    )
    
    client = SocialAPIClient(use_mock=True)
    social_json = client.get_mock_social_data()
    
    print("\n[순방향 테스트 - Push]")
    result_push = handler.handle_push(social_json)
    print(f"Action: {result_push['action']}")
    print(f"Detected: {result_push.get('detected_keywords', [])}")
    print(f"Message: {result_push.get('message', 'N/A')[:200]}...")
    
    print("\n[역방향 테스트 - Query]")
    result_query = handler.handle_query("화재 관련 SNS 반응은?", keyword="화재")
    print(f"Action: {result_query['action']}")
    print(f"Message: {result_query['message'][:200]}...")
