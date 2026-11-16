#!/usr/bin/env python3
"""Milvus Lite DB 파일을 만들고 disaster_manual 에 예시 문단을 넣는다.

앱은 기동 시 --db 파일이 존재해야 한다. 기본으로 seed/synthetic_manual.json 의
합성 예시 8건(미리 계산한 768d 벡터 포함)을 disaster_manual 에만 넣는다.
pymilvus 만 쓰므로 모델 다운로드 없이 오프라인으로 동작한다. sensor_vision 은 비워 둔다.
문단을 바꾸려면 scripts/build_synthetic_manual.py 로 JSON 을 다시 만든다.

    python init_db.py --db db/fire.db
    python init_db.py --db db/fire.db --seed ""     # 빈 DB
"""

import argparse
import json
from pathlib import Path

from pymilvus import MilvusClient

# 두 컬렉션 모두 검색 벡터는 텍스트 임베딩(768d, jhgan/ko-sroberta-multitask)이다.
# searcher.search_by_text 가 self.collections 전체를 같은 텍스트 벡터로 검색하므로
# 한 컬렉션만 차원이 달라도 "vector dimension mismatch" 로 질의가 실패한다.
# CLIP 512d 이미지 벡터는 검색 벡터가 아니라 image_embedding 필드에 따로 저장된다.
# build_image_db.py / build_sensor_vision_db.py 의 create_collection 과 동일하게 맞춘다.
TEXT_DIM = 768
METRIC = "COSINE"


def load_seed(seed_path: str, names):
    """DB 파일을 만들기 전에 시드 JSON 을 검증한다 (잘못된 시드로 반쯤 만든 DB가 남지 않게)."""
    path = Path(seed_path)
    if not path.is_file():
        raise SystemExit(f"오류: 시드 파일이 없습니다: {path}")
    seed = json.loads(path.read_text(encoding="utf-8"))
    if seed["collection"] not in names:
        raise SystemExit(f"오류: 시드 대상 컬렉션 '{seed['collection']}' 이 --collections 에 없습니다")
    if seed["dim"] != TEXT_DIM:
        raise SystemExit(f"오류: 시드 벡터 차원 {seed['dim']} 이 {TEXT_DIM} 이 아닙니다: {path}")
    bad = [r["doc_id"] for r in seed["records"] if len(r["vector"]) != TEXT_DIM]
    if bad:
        raise SystemExit(f"오류: 벡터 차원이 맞지 않는 레코드: {', '.join(bad)}")
    return seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="db/fire.db", help="만들 Milvus Lite 파일 경로")
    ap.add_argument("--collections", default="disaster_manual,sensor_vision",
                    help="만들 컬렉션 이름 (쉼표 구분)")
    ap.add_argument("--seed", default="seed/synthetic_manual.json",
                    help="disaster_manual 에 넣을 문단 JSON. 빈 문자열이면 넣지 않는다")
    args = ap.parse_args()

    path = Path(args.db)
    if path.exists():
        raise SystemExit(f"오류: 이미 존재합니다: {path} (덮어쓰지 않습니다)")
    names = [c.strip() for c in args.collections.split(",") if c.strip()]
    seed = load_seed(args.seed, names) if args.seed else None
    path.parent.mkdir(parents=True, exist_ok=True)

    client = MilvusClient(str(path))
    for name in names:
        client.create_collection(collection_name=name, dimension=TEXT_DIM,
                                 metric_type=METRIC)
        print(f"  컬렉션 생성: {name} (dim={TEXT_DIM}, metric={METRIC})")
    if seed:
        client.insert(collection_name=seed["collection"], data=seed["records"])
        label = "합성 예시" if seed["synthetic"] else "문서"
        print(f"  {label} {len(seed['records'])}건 삽입: {seed['collection']} ({args.seed})")
    print(f"완료: {path}")


if __name__ == "__main__":
    main()
