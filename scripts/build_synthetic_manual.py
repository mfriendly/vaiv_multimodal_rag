#!/usr/bin/env python3
"""disaster_manual 컬렉션에 넣을 문단 + 768d 벡터를 JSON 하나로 만든다.

init_db.py 는 이 JSON 을 pymilvus 만으로(모델 없이, 오프라인) 삽입한다.
임베딩은 GradioSearcher.search_by_text 와 같은 모델·정규화를 쓴다.

    # 저장소에 동봉된 합성 예시 8건을 다시 만든다
    python scripts/build_synthetic_manual.py

    # 실제 문서로 만든다 (한 줄에 {"doc_id", "title", "content", ...} 하나)
    python scripts/build_synthetic_manual.py --input my_docs.jsonl --out seed/my_manual.json
"""

import argparse
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

LABEL = "[가상 예시] "

# 직접 작성한 일반적인 화재 안전 문단이다. 실제 기관 매뉴얼을 옮기거나 바꿔 쓴 것이 아니다.
SYNTHETIC_PARAGRAPHS = [
    ("화재 발견 직후 알리기",
     "불이나 연기를 처음 본 사람은 혼자 끄려고 시간을 쓰기 전에 주변 사람에게 큰 소리로 "
     "상황을 알리고 가장 가까운 화재경보 발신기를 누릅니다. 경보가 울리면 건물 안의 다른 "
     "사람들도 동시에 대피를 시작할 수 있습니다."),
    ("대피 경로와 계단 이용",
     "대피할 때는 엘리베이터 대신 계단을 씁니다. 정전이나 연기 유입으로 엘리베이터가 층 "
     "사이에 멈출 수 있기 때문입니다. 평소 자신이 있는 층에서 계단까지 가는 길을 두 가지 "
     "이상 알아 두면, 한쪽이 막혔을 때 바로 다른 길을 고를 수 있습니다."),
    ("연기 속에서 이동하기",
     "뜨거운 연기는 천장 쪽부터 차오르므로 바닥 가까운 공기가 상대적으로 깨끗합니다. 연기가 "
     "보이면 허리를 굽히거나 기어서 이동하고, 옷소매나 천으로 코와 입을 가린 채 벽을 한 손으로 "
     "짚으며 출구 방향으로 나아갑니다."),
    ("문을 열기 전 확인",
     "닫힌 문을 열기 전에는 손등을 문과 손잡이에 잠시 대 봅니다. 뜨겁게 느껴지면 문 너머에 "
     "불이 있을 수 있으니 열지 말고 다른 경로를 찾습니다. 차갑다면 몸을 문 옆으로 비킨 채 "
     "천천히 열어 연기나 열기가 밀려오는지 확인합니다."),
    ("소화기는 초기 화재에만",
     "소화기는 불이 휴지통 하나 정도 크기일 때만 시도하고, 그보다 크거나 천장으로 번지기 "
     "시작하면 즉시 포기하고 대피합니다. 사용할 때는 등 뒤에 출구를 둔 채 안전핀을 뽑고, "
     "노즐을 불꽃이 아닌 불이 붙은 물체의 아래쪽에 맞춘 뒤 손잡이를 눌러 좌우로 고르게 뿌립니다."),
    ("실험실 화재 대응",
     "실험실에서 불이 나면 안전하게 손이 닿는 경우에 한해 가스 밸브와 가열 장치 전원을 먼저 "
     "잠급니다. 시약에 따라 물을 뿌리면 오히려 불이 커질 수 있으므로 어떤 물질이 타는지 모르면 "
     "직접 끄려 하지 말고, 흄후드 창을 내린 뒤 실험실 문을 닫고 나와 도착한 소방대원에게 "
     "실험실에 어떤 물질이 있는지 알립니다."),
    ("119 신고할 때 말할 내용",
     "119에는 안전한 장소로 나온 뒤 전화합니다. 건물 이름과 주소, 불이 난 층과 위치, 안에 "
     "남아 있는 사람이 있는지를 순서대로 말하고, 상황실이 끊으라고 할 때까지 전화를 먼저 "
     "끊지 않습니다."),
    ("대피 후 집결과 재진입 금지",
     "건물 밖으로 나오면 미리 정해 둔 집결 장소로 이동해 함께 있던 사람들이 모두 나왔는지 "
     "확인합니다. 빠진 사람이 있으면 직접 다시 들어가지 말고 소방대원에게 그 사람의 마지막 "
     "위치를 알려 줍니다. 소방 당국이 안전하다고 알리기 전까지는 물건을 가지러 건물에 다시 "
     "들어가지 않습니다."),
]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="seed/synthetic_manual.json", help="쓸 JSON 경로")
    ap.add_argument("--input", default="",
                    help="실제 문서 jsonl (한 줄에 doc_id/title/content 필수, source/date/url/"
                         "category/topic 선택). 비우면 내장 합성 예시를 쓴다")
    ap.add_argument("--model", default="jhgan/ko-sroberta-multitask",
                    help="텍스트 임베딩 모델 (searcher.GradioSearcher 와 같아야 한다)")
    ap.add_argument("--device", default="cpu", help="임베딩 장치 (재현성을 위해 기본 cpu)")
    ap.add_argument("--collection", default="disaster_manual", help="init_db.py 가 넣을 컬렉션")
    return ap.parse_args()


def synthetic_records():
    return [{
        "doc_id": f"synthetic-manual-{i:04d}",
        "title": title,
        "content": LABEL + body,
        "source": "synthetic",
        "category": "manual",
        "topic": "fire",
    } for i, (title, body) in enumerate(SYNTHETIC_PARAGRAPHS, start=1)]


def input_records(path: str):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    for n, r in enumerate(rows, start=1):
        missing = [k for k in ("doc_id", "title", "content") if not r.get(k)]
        if missing:
            raise SystemExit(f"오류: {path} {n}번째 줄에 {', '.join(missing)} 가 없습니다")
    return rows


def main():
    args = parse_args()
    synthetic = not args.input
    docs = synthetic_records() if synthetic else input_records(args.input)

    model = SentenceTransformer(args.model, device=args.device)
    vecs = model.encode([d["content"] for d in docs], normalize_embeddings=True).tolist()
    dim = len(vecs[0])

    records = []
    for i, (d, vec) in enumerate(zip(docs, vecs), start=1):
        records.append({
            "id": i,
            "doc_id": d["doc_id"][:200],
            "title": d["title"][:500],
            "content": d["content"][:5000],
            "date": d.get("date", ""),
            "url": d.get("url", ""),
            "source": d.get("source", "")[:200],
            "category": d.get("category", "manual"),
            "topic": d.get("topic", "")[:100],
            "has_image": False,
            "image_path": "",
            "image_embedding": "[]",
            "vector": vec,
        })

    header = {
        "synthetic": synthetic,
        "note": ("지어낸 예시 문단입니다. 실제 기관 매뉴얼이나 공식 지침이 아니며, "
                 "클론 직후 검색이 동작하는지 확인하는 용도입니다.") if synthetic else "",
        "collection": args.collection,
        "model": args.model,
        "normalize_embeddings": True,
        "dim": dim,
        "count": len(records),
    }
    # 벡터가 줄마다 펼쳐지지 않도록 레코드는 한 줄에 하나씩 쓴다.
    lines = ["{"]
    lines += [f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}," for k, v in header.items()]
    lines.append('  "records": [')
    lines.append(",\n".join("    " + json.dumps(r, ensure_ascii=False) for r in records))
    lines.append("  ]")
    lines.append("}")
    text = "\n".join(lines) + "\n"
    json.loads(text)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"{len(records)}건, dim={dim}, model={args.model} -> {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
