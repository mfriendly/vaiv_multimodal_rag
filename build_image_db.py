#!/usr/bin/env python3
"""vision_labeled.jsonl 카메라 이미지를 CLIP 512d로 임베딩하여 Milvus 멀티모달 컬렉션 빌드.
gradio_app.GradioSearcher.search_by_image 호환 스키마(dynamic field):
  vector(768 text), doc_id, title, content, date, url, source, category, topic,
  has_image, image_path, image_embedding(CLIP 512 JSON string).

Usage:
  python build_sensor_vision_db.py \
    --vision-jsonl sensor_data/vision_labeled.jsonl \
    --image-root sensor_data \
    --db db/fire.db --collection sensor_vision --max-normal 200
"""

import json
import argparse
from pathlib import Path

import torch
from PIL import Image
from pymilvus import MilvusClient
from transformers import CLIPProcessor, CLIPModel
from sentence_transformers import SentenceTransformer

TAG_TEXT = {
    "fire": "실내 화재가 감지된 카메라 영상. 연기와 불꽃이 관측됨.",
    "normal": "정상 상태의 실내 카메라 영상. 이상 징후 없음.",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--vision-jsonl", required=True)
    p.add_argument("--image-root", required=True)
    p.add_argument("--db", required=True)
    p.add_argument("--collection", default="sensor_vision")
    p.add_argument("--max-normal", type=int, default=200)
    p.add_argument("--text-model", default="jhgan/ko-sroberta-multitask")
    p.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_records(path, max_normal):
    fire, normal = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            tag = r["metadata"]["disaster_type"]["main_tag"]
            (fire if tag == "fire" else normal).append(r)
    print(f"vision_labeled: fire={len(fire)} normal={len(normal)} (normal capped at {max_normal})")
    return fire + normal[:max_normal]


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    clip = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained(args.clip_model)
    text_model = SentenceTransformer(args.text_model, device=device)

    records = load_records(args.vision_jsonl, args.max_normal)
    root = Path(args.image_root)

    contents = [TAG_TEXT.get(r["metadata"]["disaster_type"]["main_tag"], "카메라 영상") for r in records]
    text_vecs = text_model.encode(contents, normalize_embeddings=True, show_progress_bar=True).tolist()

    data = []
    for idx, (r, content, tvec) in enumerate(zip(records, contents, text_vecs)):
        blob = r["data"]["blob_uri"]
        img = Image.open(root / blob).convert("RGB")
        inputs = clip_proc(images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            feat = clip.get_image_features(**inputs)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        img_vec = feat[0].cpu().tolist()

        tag = r["metadata"]["disaster_type"]["main_tag"]
        data.append({
            "id": idx,
            "vector": tvec,
            "doc_id": r["id"][:200],
            "title": content[:500],
            "content": content[:5000],
            "date": "",
            "url": "",
            "source": "sensor_camera",
            "category": "disaster",
            "topic": tag[:100],
            "has_image": True,
            "image_path": str((root / blob).resolve())[:500],
            "image_embedding": json.dumps(img_vec),
        })

    client = MilvusClient(args.db)
    if client.has_collection(args.collection):
        client.drop_collection(args.collection)
    client.create_collection(collection_name=args.collection, dimension=768, metric_type="COSINE")
    client.insert(collection_name=args.collection, data=data)
    print(f"inserted {len(data)} rows into '{args.collection}' @ {args.db}")


if __name__ == "__main__":
    main()
