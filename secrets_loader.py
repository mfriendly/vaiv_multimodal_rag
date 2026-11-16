#!/usr/bin/env python3
"""모든 비밀값을 YAML 파일 하나에서 읽는 단일 로더.

이 모듈이 비밀값의 유일한 출처다. 애플리케이션 코드는 환경변수나 키 파일을 직접 읽지 않는다.
값은 어떤 경로로도 로그·예외 메시지에 담지 않는다 (키 이름과 길이만 보고한다).
"""

import logging
import os
import stat
from pathlib import Path
from typing import Dict, Iterable, Optional

import yaml

logger = logging.getLogger(__name__)

DEFAULT_SECRETS_PATH = Path("config/secrets.yaml")
EXAMPLE_PATH = Path("config/secrets.example.yaml")

# 키 이름 -> 그 키가 필요한 기능 (오류 메시지에 그대로 쓴다)
SECRET_FEATURES: Dict[str, str] = {
    "openai_api_key": "GPT 답변 생성",
    "anthropic_api_key": "Anthropic 답변 생성 (--llm anthropic)",
    "kakao_rest_api_key": "주소→좌표 변환 (거리·주변 재난 표시)",
    "naver_client_id": "실시간 기사 수집",
    "naver_client_secret": "실시간 기사 수집",
    "youtube_api_key": "YouTube 영상 수집",
    "threads_access_token": "Threads 게시물 수집",
    "forest_fires_api_key": "산불 정보 조회",
    "kma_weather_api_key": "기상청 날씨 조회",
}

_cache: Dict[str, object] = {"values": None, "path": None}


class SecretsError(RuntimeError):
    """비밀 설정 파일이 없거나 값이 올바르지 않을 때. 메시지는 한국어이며 값을 담지 않는다."""


def _check_permissions(path: Path) -> None:
    """그룹/타인이 읽을 수 있으면 경고만 한다(거부하지 않는다)."""
    mode = path.stat().st_mode
    if mode & (stat.S_IRGRP | stat.S_IROTH):
        logger.warning(
            "%s 파일을 그룹/다른 사용자가 읽을 수 있습니다 (현재 권한 %o). "
            "chmod 600 %s 을 권장합니다.", path, stat.S_IMODE(mode), path,
        )


def load(path: Optional[str] = None, reload: bool = False) -> Dict[str, str]:
    """YAML을 읽어 {키: 값} 사전을 돌려준다. 파일이 없으면 SecretsError."""
    target = Path(path) if path else DEFAULT_SECRETS_PATH
    if not reload and _cache["values"] is not None and _cache["path"] == str(target):
        return _cache["values"]

    if not target.is_file():
        raise SecretsError(
            f"비밀 설정 파일이 없습니다: {target}\n"
            f"  {EXAMPLE_PATH} 를 {target} 로 복사한 뒤 값을 채우세요.\n"
            f"  예: mkdir -p {target.parent} && cp {EXAMPLE_PATH} {target} && chmod 600 {target}"
        )
    _check_permissions(target)

    loaded = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise SecretsError(f"비밀 설정 파일 형식이 올바르지 않습니다 (최상위가 매핑이어야 합니다): {target}")

    values = {k: ("" if v is None else str(v)) for k, v in loaded.items()}
    unknown = sorted(set(values) - set(SECRET_FEATURES))
    if unknown:
        logger.warning("%s 에 알 수 없는 키가 있습니다(무시): %s", target, ", ".join(unknown))

    _cache["values"], _cache["path"] = values, str(target)
    return values


def _validate_format(name: str, value: str) -> None:
    """값 자체는 절대 메시지에 넣지 않는다. 이름과 길이만 쓴다."""
    if value != value.strip():
        raise SecretsError(
            f"비밀 값 '{name}' 앞뒤에 공백이 남아 있습니다 (길이 {len(value)}). 공백을 제거하세요."
        )
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        raise SecretsError(
            f"비밀 값 '{name}' 이 따옴표로 감싸여 있습니다 (길이 {len(value)}). 따옴표를 제거하세요."
        )
    if name == "openai_api_key" and not value.startswith("sk-"):
        raise SecretsError(
            f"비밀 값 '{name}' 형식이 올바르지 않습니다 (길이 {len(value)}). OpenAI 키는 'sk-' 로 시작합니다."
        )


def require(names: Iterable[str], path: Optional[str] = None) -> Dict[str, str]:
    """지정한 키들이 비어 있지 않고 형식이 맞는지 확인한 뒤 돌려준다.

    현재 실행 인자로 켜진 기능에 필요한 키만 넘겨야 한다."""
    values = load(path)
    out = {}
    for name in names:
        value = values.get(name, "")
        if not value:
            feature = SECRET_FEATURES.get(name, "해당 기능")
            raise SecretsError(
                f"비밀 값 '{name}' 이 비어 있습니다. {feature}에 필요합니다.\n"
                f"  {_cache['path']} 의 '{name}' 항목을 채우세요."
            )
        _validate_format(name, value)
        out[name] = value
    return out


def get(name: str, path: Optional[str] = None) -> str:
    """키 하나를 읽는다. 없거나 비어 있으면 빈 문자열(선택 기능용)."""
    return load(path).get(name, "")


def export_to_env(names: Iterable[str], path: Optional[str] = None) -> None:
    """자체 설정을 쓰는 외부 패키지(news_api_collector 등)에 값을 전달해야 할 때만 쓴다.

    해당 패키지는 우리가 수정하지 않으므로 호출 직전 프로세스 환경에 올려 준다."""
    values = load(path)
    for name in names:
        value = values.get(name, "")
        if value:
            os.environ[name.upper()] = value
