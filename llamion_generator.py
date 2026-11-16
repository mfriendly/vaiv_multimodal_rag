"""
Llamion Answer Generator

SigLIP + MLPProjector + LLaMA-14B (LoRA) 로컬 추론 기반 답변 생성.
projector_bestcodes_yoon/eval_test_only.py 의 모델 로딩/추론 로직 재활용.

Usage:
    gen = LlamionGenerator()          # lazy load
    gen.load_model()                  # explicit load (or auto on first call)
    answer = gen.generate(query="화재 상황을 설명해주세요", image_path="fire.jpg")
    answer = gen.generate(query="대피 방법은?")  # text-only도 가능
"""

import os
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any

import torch
import torch.nn as nn
from PIL import Image

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).parent
DEFAULT_OUT_DIR = str(PROJECT_DIR / "output_e1_full")
DEFAULT_LORA_DIR = str(PROJECT_DIR / "output_e1_full" / "lora_best")
DEFAULT_PROJ_PATH = str(PROJECT_DIR / "output_e1_full" / "projector_best.pt")

BASE_LM_ID = "/mnt/nvme01/huggingface/models/Vaiv/GeM2-Llamion-14B-LongChat"
VISION_ID = "google/siglip-so400m-patch14-384"
IMAGE_SIZE = 384
DTYPE = torch.bfloat16


class MLPProjector(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        B, L, D = x.shape
        y = self.net(x.view(-1, D))
        return y.view(B, L, -1)


def _replace_image_tokens(input_ids, input_embeds, image_token_id, img_feats):
    B, L, D = input_embeds.shape
    _, L_v, _ = img_feats.shape
    for b in range(B):
        positions = (input_ids[b] == image_token_id).nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            continue
        replace_len = min(positions.numel(), L_v)
        for i in range(replace_len):
            input_embeds[b, positions[i], :] = img_feats[b, i, :]
    return input_embeds


class LlamionGenerator:
    """
    Llamion 기반 답변 생성기.
    lazy loading: load_model()이 호출될 때 실제 모델 로드.
    """

    def __init__(
        self,
        lora_dir: str = DEFAULT_LORA_DIR,
        proj_path: str = DEFAULT_PROJ_PATH,
        device: str = "cuda",
        max_new_tokens: int = 512,
    ):
        self.lora_dir = lora_dir
        self.proj_path = proj_path
        self.device = device
        self.max_new_tokens = max_new_tokens

        self.tokenizer = None
        self.image_token_id = None
        self.vision = None
        self.processor = None
        self.model = None
        self.projector = None
        self.num_image_tokens = None
        self._loaded = False

    @property
    def is_available(self) -> bool:
        return Path(self.lora_dir).is_dir() and Path(self.proj_path).exists()

    def load_model(self):
        if self._loaded:
            return
        if not self.is_available:
            raise FileNotFoundError(
                f"Llamion weights not found: lora={self.lora_dir}, proj={self.proj_path}"
            )

        from transformers import AutoTokenizer, LlamaForCausalLM, SiglipVisionModel, SiglipImageProcessor
        from peft import PeftModel

        logger.info("Loading Llamion models (SigLIP + LLaMA-14B + LoRA + Projector)...")

        self.tokenizer = AutoTokenizer.from_pretrained(self.lora_dir, use_fast=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.image_token_id = self.tokenizer.convert_tokens_to_ids("<image>")

        self.vision = SiglipVisionModel.from_pretrained(
            VISION_ID, torch_dtype=DTYPE
        ).eval().to(self.device)
        for p in self.vision.parameters():
            p.requires_grad = False
        self.processor = SiglipImageProcessor.from_pretrained(VISION_ID)

        base = LlamaForCausalLM.from_pretrained(
            BASE_LM_ID, torch_dtype=DTYPE, device_map={"": self.device},
        )
        base.resize_token_embeddings(len(self.tokenizer))
        self.model = PeftModel.from_pretrained(base, self.lora_dir, torch_dtype=DTYPE)
        self.model.eval()

        self.projector = MLPProjector(
            in_dim=self.vision.config.hidden_size,
            hidden_dim=4 * self.model.config.hidden_size,
            out_dim=self.model.config.hidden_size,
        ).to(self.device).to(DTYPE)
        state = torch.load(self.proj_path, map_location="cpu")
        self.projector.load_state_dict(state, strict=False)
        self.projector.eval()

        self.num_image_tokens = (IMAGE_SIZE // self.vision.config.patch_size) ** 2
        self._loaded = True
        logger.info(f"Llamion loaded: num_image_tokens={self.num_image_tokens}")

    def _encode_image(self, image_path: str) -> torch.Tensor:
        img = Image.open(image_path).convert("RGB")
        pix = self.processor(
            images=img, return_tensors="pt",
            size={"height": IMAGE_SIZE, "width": IMAGE_SIZE},
        )["pixel_values"].to(self.device).to(DTYPE)
        with torch.no_grad():
            v_feats = self.vision(pix).last_hidden_state
            img_feats = self.projector(v_feats)
        return img_feats

    def generate(
        self,
        query: str,
        image_path: Optional[str] = None,
        system_prompt: str = "",
        max_new_tokens: Optional[int] = None,
    ) -> str:
        """
        텍스트 (+ 선택적 이미지) → 답변 생성.

        Args:
            query: 사용자 질문/프롬프트
            image_path: 이미지 경로 (없으면 text-only)
            system_prompt: 시스템 프롬프트 (3-Layer 등)
            max_new_tokens: 최대 생성 토큰 수
        """
        if not self._loaded:
            self.load_model()

        max_tok = max_new_tokens or self.max_new_tokens

        if image_path and Path(image_path).exists():
            img_feats = self._encode_image(image_path)
            image_tokens = " ".join(["<image>"] * self.num_image_tokens)
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{image_tokens} {query}"
            else:
                full_prompt = f"{image_tokens} {query}"
        else:
            img_feats = None
            full_prompt = f"{system_prompt}\n\n{query}" if system_prompt else query

        enc = self.tokenizer(
            full_prompt, return_tensors="pt", truncation=True, max_length=1024,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}

        with torch.no_grad():
            input_embeds = self.model.get_input_embeddings()(enc["input_ids"])
            if img_feats is not None:
                input_embeds = _replace_image_tokens(
                    enc["input_ids"], input_embeds, self.image_token_id, img_feats
                )
            out_ids = self.model.generate(
                inputs_embeds=input_embeds,
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_tok,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        return self.tokenizer.decode(out_ids[0], skip_special_tokens=True)
