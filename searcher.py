#!/usr/bin/env python3
"""
Milvus 멀티모달 검색(GradioSearcher)과 사용자 프로필(USER_PROFILES, get_user_context).

app.py 가 가져다 쓰는 모듈이며 단독 실행 진입점은 없다.
"""

from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import from project modules
from pymilvus import MilvusClient

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

try:
    from transformers import CLIPProcessor, CLIPModel
    import torch
    from PIL import Image
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    logger.warning("CLIP not available - image search disabled")

import numpy as np
import json
import os


# 사용자별 위치 정보 (predefined)
USER_PROFILES = {
    "user_001": {
        "name": "에이미",
        "location": "서울시 강남구 역삼동",
        "lat": 37.5000,
        "lon": 127.0365,
        "building": "역삼타워 15층",
        "nearby_shelter": "역삼초등학교 대피소"
    },
    "user_002": {
        "name": "스티브",
        "location": "서울시 종로구 세종로",
        "lat": 37.5759,
        "lon": 126.9769,
        "building": "정부서울청사",
        "nearby_shelter": "광화문광장 임시대피소"
    },
    "user_003": {
        "name": "제이미",
        "location": "부산시 해운대구 우동",
        "lat": 35.1631,
        "lon": 129.1635,
        "building": "해운대 마린시티",
        "nearby_shelter": "해운대해수욕장 대피소"
    },
    "user_004": {
        "name": "크리스",
        "location": "대구시 중구 동성로",
        "lat": 35.8714,
        "lon": 128.5956,
        "building": "대구백화점",
        "nearby_shelter": "국채보상운동기념공원"
    },
    "user_005": {
        "name": "크리스티나",
        "location": "서울시 서대문구 신촌동",
        "lat": 37.5665,
        "lon": 126.9387,
        "building": "연세대학교 신촌캠퍼스",
        "nearby_shelter": "연세대학교 대운동장 대피소"
    },
    "user_demo": {
        "name": "대니",
        "location": "서울시 서대문구 대현동 (이대역 인근)",
        "lat": 37.5665,
        "lon": 126.9780,
        "building": "연세대학교 신촌캠퍼스",
        "nearby_shelter": "연세대학교 대운동장 대피소"
    },
    "guest": {
        "name": "게스트",
        "location": "위치 미지정",
        "lat": None,
        "lon": None,
        "building": None,
        "nearby_shelter": None
    }
}


def get_user_context(user_id: str) -> str:
    """사용자 위치 정보를 LLM 컨텍스트로 변환"""
    if user_id not in USER_PROFILES or user_id == "guest":
        return ""
    
    p = USER_PROFILES[user_id]
    return f"""
[사용자 위치 정보]
- 이름: {p['name']}
- 현재 위치: {p['location']}
- 건물: {p['building']}
- 좌표: ({p['lat']}, {p['lon']})
- 가까운 대피소: {p['nearby_shelter']}
"""


class GradioSearcher:
    """Gradio용 간소화된 검색 클래스 (run_search.py의 MultimodalSearcher 기반)"""
    
    def __init__(self, db_file: str, collections: List[str], text_model: str = "jhgan/ko-sroberta-multitask"):
        self.collections = collections if isinstance(collections, list) else [collections]
        self.client = MilvusClient(db_file)
        self.db_file = db_file
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {device}")
        
        self.text_embeddings = HuggingFaceEmbeddings(
            model_name=text_model,
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        if CLIP_AVAILABLE:
            self.device = device
            self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
            self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            logger.info("CLIP model loaded for image search")
    
    def search_by_text(self, query: str, top_k: int = 5, topic: str = None) -> List[Dict]:
        """텍스트 검색"""
        filter_expr = f'topic == "{topic}"' if topic and topic != "all" else None
        query_vector = self.text_embeddings.embed_query(query)
        
        all_results = []
        for coll in self.collections:
            if not self.client.has_collection(coll):
                logger.warning(f"Collection '{coll}' not found, skipping")
                continue
            
            results = self.client.search(
                collection_name=coll,
                data=[query_vector],
                limit=top_k,
                filter=filter_expr,
                output_fields=["doc_id", "title", "content", "date", "source", "has_image", "image_path", "category", "topic"]
            )
            
            for hit in (results[0] if results else []):
                hit['_collection'] = coll
                all_results.append(hit)
        
        all_results.sort(key=lambda x: x.get('distance', 0), reverse=True)
        return all_results[:top_k]
    
    def search_by_image(self, image_path: str, top_k: int = 5) -> List[Dict]:
        """이미지 검색"""
        if not CLIP_AVAILABLE:
            logger.error("CLIP not available for image search")
            return []
        
        image = Image.open(image_path).convert('RGB')
        inputs = self.clip_processor(images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            img_features = self.clip_model.get_image_features(**inputs)
            img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        
        query_vec = img_features.cpu().numpy().flatten().tolist()
        
        all_results = []
        for coll in self.collections:
            if not self.client.has_collection(coll):
                continue
            
            # 이미지가 있는 문서만 검색
            results = self.client.search(
                collection_name=coll,
                data=[self.text_embeddings.embed_query("화재")],
                limit=500,
                filter="has_image == true",
                output_fields=["doc_id", "title", "content", "date", "source", "has_image", "image_path", "image_embedding", "category", "topic"]
            )
            
            for r in (results[0] if results else []):
                entity = r.get('entity', {})
                emb_str = entity.get('image_embedding', '[]')
                if not emb_str or emb_str == '[]':
                    continue
                
                stored_vec = json.loads(emb_str)
                sim = np.dot(query_vec, stored_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(stored_vec) + 1e-8)
                r['distance'] = float(sim)
                r['_collection'] = coll
                all_results.append(r)
        
        all_results.sort(key=lambda x: x['distance'], reverse=True)
        return all_results[:top_k]

