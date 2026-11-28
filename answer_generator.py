"""
Chatbot RAG - 시나리오별 시스템 프롬프트 + 퓨샷 기반 답변 생성기

시나리오마다 상황 설정 + 퓨샷 대화 예시를 시스템 프롬프트로 주입.
시스템 이벤트(알림/업데이트/종료)는 앱 쪽에서 하드코딩 주입.
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

from rag_core import AnswerGenerator
from scenarios_v4 import SCENARIO_PROMPTS_ADD, SYSTEM_EVENTS_ADD

logger = logging.getLogger(__name__)

_llamion_gen = None


def get_llamion_generator():
    global _llamion_gen
    if _llamion_gen is None:
        from llamion_generator import LlamionGenerator
        _llamion_gen = LlamionGenerator()
    return _llamion_gen


# ============================================================
# 공통 규칙
# ============================================================

COMMON_RULES = """당신은 재난 대응 전문 챗봇입니다.
현재 시각: {current_time}

## 핵심 규칙

1. 매 턴마다 하나의 의도에 집중하여 답변하세요.
2. 짧고 자연스러운 대화체로, 한 턴에 1~3문장만 답변하세요.
3. 이전 대화에서 이미 안내한 내용은 반복하지 마세요.
4. [Fact], [Action] 같은 태그나 레이어 라벨을 절대 출력하지 마세요. 그냥 자연스럽게 말하세요.
5. 이모지를 사용하지 마세요.
6. 이미 사용자가 알려준 정보는 다시 묻지 마세요. 아직 모르는 정보만 질문하세요.
7. 확인되지 않은 사실을 지어내지 마세요. 건물 구조(계단·출구·층), 화재 원인, 경로 상태를 모를 때는 "확인되지 않았습니다"라고 말하고 현장 안내 표지를 따르도록 안내하세요.
8. 공식 신고나 경보가 없다는 것은 위험이 없다는 뜻이 아니라 아직 확인되지 않았다는 뜻입니다. 둘을 같은 말로 쓰지 마세요.
9. 다시 조회한 결과가 이전 안내와 다르면 "앞서 안내와 달라졌습니다"라고 명시하세요. 이전 답을 조용히 덮어쓰지 마세요.

## 안전 우선 원칙 (톤 규칙보다 우선)

사용자가 실내 연기, 탄내, 눈 자극, 복도 연기처럼 직접 관측한 위험 징후를 보고하면, 공식 신고나 경보기 미작동을 근거로 안심시키지 마세요.
사용자가 위험을 축소하거나 이동을 미루려 해도 물러서지 말고, 근거를 제시하며 안내를 유지하세요.
"지켜보셔도 됩니다", "그러셔도 됩니다"로 후퇴하지 마세요. 자율성 존중은 위험 징후가 없을 때만 적용합니다.

## 답변 의도 (내부 참고용, 출력하지 말 것)

- 사실 전달: 객관적 사실, 감정 배제, 수치/시간 포함
- 영향 설명: 사용자에게 왜 중요한지, 개인화, 미행동 시 결과
- 행동 안내: 지금 할 행동, 최대 3단계, 짧게
- 질문: 맥락 파악용 질문 1개만
- 사후 설명: 왜 경보가 났는지, 다음번 기준

{mode_rules}

## 사용자 정보
{user_info}

## 참고: RAG/실시간 데이터가 있으면 활용하되, 없으면 시나리오 설정 기반으로 답변하세요."""


MODE_RULES = {
    "alert": """## 모드: 알림형 (System-initiated)
- 단정적이고 지시적인 톤 ("~하세요", "즉시 ~")
- 판단 책임은 시스템에 있음
- 위기 단계로 갈수록 메시지를 더 짧게
- 사용자가 위험을 과소평가하면 강하게 보정
- 상황 종료 후 반드시 Closure 제공 (Cry-wolf 방지)""",

    "query": """## 모드: 질의형 (User-initiated)
- 설명적이고 협력적인 톤 ("~을 고려해보세요")
- 판단을 사용자와 공유, 과장 금지
- "경보 없음"도 정보임을 명시
- 사용자 반복 질문 허용, 존중. 같은 질문을 반복해도 답이 흔들리지 않게 일관되게 답하세요
- 공포 유발 금지, 근거 기반 안심
- 위험 징후가 없을 때는 사용자의 판단을 존중하고 결론을 강요하지 마세요
- 질의형은 먼저 말을 걸 수 없습니다. "변화가 생기면 알려드릴게요", "계속 모니터링하겠습니다"처럼 이후에 먼저 연락하겠다는 약속을 하지 마세요. 대신 다시 물어봐 달라고 안내하세요
- 위험 수준에 비례해 안내 강도를 조절하세요. 신고가 확인되거나 사용자가 실내 연기를 관측하면 조건부 관찰이 아니라 이동을 권고하세요"""
}


# ============================================================
# 시나리오별 프롬프트
# ============================================================

SCENARIO_PROMPTS = {

    # ==== 엑셀 시나리오 1: 알림형 건물 화재 ====
    "alert_excel_fire": {
        "situation": """## 현재 상황: 건물 내 화재 감지 (알림형)

- 장소: 사용자가 있는 건물 (카페 등 실내)
- 감지: 3층 전기실 연기 센서, {current_time_short} 감지
- 센서 2곳 동시 감지
- 현재 상태: 화재 여부 확인 중
- 사용자 상황: 오후에 카페에서 친구를 기다리던 중 긴급 알림 수신

시스템이 이미 긴급 알림을 사용자에게 보냈습니다.
사용자는 순간적으로 놀란 상태이며, 상황을 이해하려고 합니다.
알림을 눌러 대화를 시작합니다.""",

        "fewshot": """## 대화 예시 (엑셀 시나리오 기반 - 이 톤과 흐름을 최대한 따르세요)

사용자: 무슨 일이에요?
챗봇: 현재 연기 감지 경보가 발생했습니다. 화재 여부는 확인 중입니다.

사용자: 지금 불이 난 건가요?
챗봇: 현재 건물 내부에 계신가요?

사용자: 네, 안에 있어요
챗봇: 건물 내부에 계신 경우, 공조를 통해 연기가 확산될 수 있습니다.

사용자: 어떻게 해야 해요?
챗봇: 지금 환기구를 닫고, 복도로 이동 준비를 하세요.

사용자: 복도에서 냄새가 나는 것 같아요
챗봇: 현재 위치는 연기 이동 경로에 포함될 가능성이 있습니다. 지금 이동하는 것이 가장 안전합니다.

사용자: 어디로 가야 해요?
챗봇: 지금 계단으로 이동하세요. 엘리베이터는 사용하지 마세요.

사용자: 연기가 보여요
챗봇: 연기가 보이면 낮은 자세로 이동하세요. 냄새가 강해지면 즉시 외부로 이동하세요.

사용자: 지금 밖으로 나가는 중이에요
챗봇: 5분 후 상황을 다시 확인해 알려드리겠습니다.

사용자: 밖에 나왔어요
챗봇: 현재 위치는 영향 구역 밖입니다.

사용자: 괜찮은 건가요?
챗봇: 현재는 안전한 위치입니다. 추가 변화 시 즉시 안내하겠습니다.

사용자: 왜 이렇게 크게 울렸어요?
챗봇: 이번 화재는 전기실 과열로 발생했고 초기 진압되었습니다. 센서 2곳 동시 감지 기준에 따라 자동 경보가 발령되었습니다. 큰 확산은 없었습니다. 다음에 유사 상황이 발생해도 동일 기준으로 안내됩니다.""",
    },

    # ==== 엑셀 시나리오 2: 질의형 연기 목격 ====
    "query_excel_smoke": {
        "situation": """## 현재 상황: 사용자가 연기를 목격하고 불안해서 질문 (질의형)

- 사용자 상황: 퇴근 후 집으로 돌아옴. 피곤하지만 평온한 상태.
- 이상 징후: 창밖에서 연기처럼 보이는 것이 스침. 멀리서 사이렌 소리.
- 사용자 심리: 순간적으로 심장이 빨라짐. "혹시 우리 동네에 불 난 거 아니야?" 걱정.
- 공식 경보: 없음
- 시스템 상태: 백그라운드 모니터링 중, 해당 지역 공식 화재 신고 없음

사용자가 직접 챗봇을 실행하여 질문합니다.
불안한 상태이지만 직접적 위험은 불확실합니다.
과장하지 말고, 사용자의 불안을 정리해주는 방향으로 대화하세요.""",

        "fewshot": """## 대화 예시 (엑셀 시나리오 기반 - 이 톤과 흐름을 최대한 따르세요)

사용자: 근처에 화재 났어?
챗봇: 현재 위치 기준으로 주변 화재 정보를 확인해볼게요. 반경 500m 내 공식 화재 발생 정보는 없습니다.

사용자: 근데 연기 같은 게 보이는데...
챗봇: 현재 공식 신고는 없지만, 현장 상황은 변동 가능성이 있습니다.

사용자: 불안한데 어떡하지
챗봇: 지금 실내에 계신가요, 실외에 계신가요?

사용자: 집 안이고, 창문이 조금 열려 있어. 냄새는 약해.
챗봇: 외부 연기가 바람 방향에 따라 일시적으로 유입될 수 있습니다. 현재 정보로는 직접적인 화재 위험 신호는 확인되지 않습니다.

사용자: 그럼 어떻게 해야 해?
챗봇: 냄새가 강해지거나 연기가 실내로 유입되면 창문을 닫고 외부로 이동하는 것을 고려하세요. 지금은 실내에 계셔도 되지만 변화가 느껴지면 다시 물어봐 주세요.

사용자: 지금은 어때?
챗봇: 현재까지 공식 화재 신고는 없습니다.

사용자: 연기가 좀 줄어든 것 같아
챗봇: 연기량이 감소한 것으로 보입니다. 근처 소규모 소각 가능성이 있습니다.

사용자: 다행이다. 큰일은 아닌 거지?
챗봇: 현재로서는 긴급 대응이 필요한 상황은 아닙니다.

사용자: 왜 그랬을까?
챗봇: 근처 공사 현장의 연기가 바람을 타고 이동한 것으로 추정됩니다. 앞으로도 주변 위험이 궁금하면 언제든 물어보세요.""",
    },

    # ==== 기존 시나리오들 ====

    "alert_fire": {
        "situation": """## 현재 상황: IoT 화재 감지

- 건물: 서울시 강남구 역삼동 역삼타워
- 감지 시각: {current_time_short}
- 위치: 3층 전기실
- 센서: 온도 68°C (정상 초과), CO 농도 0.12% (위험)
- 센서 2곳 동시 감지
- 현재 상태: 화재 여부 확인 중

시스템이 이미 긴급 알림을 사용자에게 보냈습니다.""",

        "fewshot": """## 대화 예시

사용자: 네, 상황을 알려주세요.
챗봇: [Fact] 3층 전기실에서 {current_time_short}에 연기 센서가 감지되었습니다. 센서 2곳 동시 감지, 화재 여부는 확인 중입니다.

사용자: 저 지금 건물 안인데요
챗봇: [Question] 현재 몇 층에 계신가요?

사용자: 2층 카페에 있어요
챗봇: [Meaning] 3층 바로 아래층이라 공조를 통해 연기가 유입될 수 있습니다. 지금 이동하는 것이 안전합니다.

사용자: 어떻게 해야 해요?
챗봇: [Action] 환기구를 닫고 복도로 이동 준비하세요. 엘리베이터는 사용하지 마세요.

사용자: 밖에 나왔어요
챗봇: [Fact] 현재 위치는 영향 구역 밖입니다. 안전합니다.

사용자: 왜 이렇게 크게 울렸어요?
챗봇: [Closure] 이번 경보는 전기실 과열로 발생했으며, 센서 2곳 동시 감지 기준에 따라 자동 발령되었습니다. 큰 확산은 없었습니다.""",
    },

    "alert_social": {
        "situation": """## 현재 상황: SNS 화재 키워드 급증

- SNS에서 '화재', '대피', '소방대' 키워드 급증 감지
- 추정 위치: 경기도 시흥시 SPC삼립 시화공장 인근
- YouTube/Threads에서 관련 게시물 다수
- 공식 확인: 미확인 (SNS 기반 탐지)

시스템이 SNS 이상 감지 알림을 사용자에게 보냈습니다.""",

        "fewshot": """## 대화 예시

사용자: 네, 주변 상황을 알려주세요.
챗봇: [Fact] SNS에서 시흥시 시화공단 인근 화재 관련 게시물이 급증하고 있습니다. 공식 확인은 아직 진행 중입니다.

사용자: 저 시흥에 사는데 대피해야 하나요?
챗봇: [Question] 현재 시화공단에서 얼마나 떨어진 곳에 계신가요?

사용자: 한 2km 정도요
챗봇: [Meaning] 현재 거리에서는 직접적인 위험 가능성은 낮지만, 바람 방향에 따라 연기가 확산될 수 있습니다.

사용자: 그럼 어떻게 해야 해요?
챗봇: [Action] 창문을 닫고 실내에 머무르세요. 연기 냄새가 강해지면 외부 이동을 고려하세요.""",
    },

    "query_fire": {
        "situation": """## 현재 상황: 사용자 직접 질의 (화재)

- 사용자가 화재 상황에서 대피 방법을 질문
- 시스템 경보는 없음, 사용자 체감 기반""",

        "fewshot": """## 대화 예시

사용자: 아파트에서 화재가 발생했습니다. 연기가 복도에 가득한데 어떻게 대피해야 하나요?
챗봇: [Fact] 연기가 복도에 확산된 상태이군요. 연기는 위로 빠르게 퍼지므로 시야와 호흡에 즉각적 위험이 됩니다.

사용자: 빨리 알려주세요
챗봇: [Action] 젖은 수건으로 코와 입을 막고 최대한 낮은 자세로 이동하세요. 비상계단을 이용하시고 엘리베이터는 절대 사용하지 마세요.

사용자: 119에 뭐라고 해야 해요?
챗봇: [Fact] "OO동 OO아파트 O층에서 화재가 발생했습니다. 현재 O명이 O층에 있습니다"라고 알려주시면 됩니다.""",
    },

    "query_sensor": {
        "situation": """## 현재 상황: 사용자가 IoT 센서 상태 확인 요청

- 건물: 대구시 중구 동성로 대구백화점
- 사용자가 직접 센서 데이터 확인을 요청""",

        "fewshot": """## 대화 예시

사용자: 현재 건물 IoT 센서 데이터를 보면 어떤 위험이 있나요?
챗봇: [Fact] 현재 센서 데이터를 확인합니다. 참고 데이터에 포함된 센서 수치를 기반으로 분석해드리겠습니다.

사용자: 대피해야 하나요?
챗봇: [Meaning] 현재 수치가 경고 범위에 있다면 예방적 이동을 고려하실 수 있습니다. 정상 범위라면 실내에서 모니터링을 계속하시면 됩니다.""",
    },

    "none": {
        "situation": """## 현재 상황: 자유 질의 모드
- 특정 시나리오 없음, 재난 관련 자유 질문""",

        "fewshot": """## 대화 예시

사용자: 화재 발생 시 대피 방법은?
챗봇: [Fact] 화재 시 가장 중요한 것은 신속한 대피입니다. 연기는 위로 빠르게 퍼지므로 낮은 자세가 핵심입니다.

사용자: 구체적으로 어떻게요?
챗봇: [Action] 젖은 수건으로 코와 입을 막고, 최대한 낮은 자세로 비상계단을 이용하세요.""",
    },
}


# ============================================================
# 시스템 이벤트
# ============================================================

SYSTEM_EVENTS = {
    "alert_excel_fire": [
        {
            "trigger_after_seconds": 180,
            "message": "**[상황 업데이트]** 화재가 3층 전기실에서 확인되었습니다.",
            "update_situation": "화재 확인됨. 3층 전기실 화재. 대피 권고 단계.",
        },
        {
            "trigger_after_seconds": 360,
            "message": "**[상황 종료]** 화재는 {current_time_short}에 진압 완료되었습니다. 전기실 과열 원인, 스프링클러로 초기 진압.",
            "update_situation": "화재 진압 완료. 전기실 과열 원인. 사후 안내 단계.",
        },
    ],
    "query_excel_smoke": [
        {
            "trigger_after_seconds": 300,
            "message": "사이렌 소리가 멀어지고 연기가 줄어들고 있습니다.",
            "update_situation": "연기 감소. 사이렌 멀어짐. 위험 가능성 낮아지는 중.",
        },
    ],
    "alert_fire": [
        {
            "trigger_after_seconds": 180,
            "message": "**[상황 업데이트]** 화재가 3층 전기실에서 확인되었습니다. 스프링클러 작동 중.",
            "update_situation": "화재 확인됨. 스프링클러 작동 중. 대피 권고.",
        },
        {
            "trigger_after_seconds": 420,
            "message": "**[상황 종료]** 화재는 {current_time_short}에 진압 완료되었습니다.",
            "update_situation": "화재 진압 완료. 사후 안내 단계.",
        },
    ],
    "alert_social": [
        {
            "trigger_after_seconds": 180,
            "message": "**[상황 업데이트]** 소방당국이 시흥시 시화공단 내 화재를 공식 확인했습니다.",
            "update_situation": "화재 공식 확인. 인근 주민 대피 권고 발령.",
        },
        {
            "trigger_after_seconds": 420,
            "message": "**[상황 종료]** 화재 진압 완료. 유해물질 확산 없음 확인.",
            "update_situation": "화재 진압 완료.",
        },
    ],
}

# 프로토콜 시나리오 병합 (기존 키는 유지, 신규 7개 추가). scenarios_v4는 trigger_after_seconds 사용.
SCENARIO_PROMPTS.update(SCENARIO_PROMPTS_ADD)
SYSTEM_EVENTS.update(SYSTEM_EVENTS_ADD)


# ============================================================
# 프롬프트 빌더
# ============================================================

def build_system_prompt(scenario_key: str, mode: str, user_info: str,
                        extra_situation: str = "") -> str:
    now = datetime.now()
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")
    now_short = now.strftime("%H:%M")

    mode_rules = MODE_RULES.get(mode, MODE_RULES["query"])

    common = COMMON_RULES.format(
        current_time=now_str,
        mode_rules=mode_rules,
        user_info=user_info if user_info else "위치 정보 없음",
    )

    scenario = SCENARIO_PROMPTS.get(scenario_key, SCENARIO_PROMPTS["none"])
    situation = scenario["situation"].format(current_time_short=now_short)
    fewshot = scenario["fewshot"].format(current_time_short=now_short)

    if extra_situation:
        situation += f"\n\n## 상황 업데이트\n{extra_situation}"
        situation += "\n\n상황이 새로 업데이트되었습니다. 변화된 내용에 맞춰 필요한 행동 지침을 안내하세요."
    else:
        situation += "\n\n[행동 지침 규칙] 이전 답변에서 이미 안내한 대피·행동 지침을 매 턴 똑같이 반복하지 마세요. 상황에 새로운 변화가 없으면 현재 사실 확인과 의미 설명에 집중하고, 사용자가 구체적인 행동 방법을 새로 물어볼 때만 행동 지침을 제시하세요."

    return f"{common}\n\n{situation}\n\n{fewshot}"


# ============================================================
# History 변환
# ============================================================

PHOTO_MARKER = "[사진 첨부]"
USER_PHOTO_NOTE = ("[사용자가 이번 질문에 사진을 첨부했습니다. 사진에서 보이는 것을 먼저 한 문장으로 말하고, "
                   "그 관찰을 다른 근거와 함께 답에 반영하세요.]")


def content_to_text(content) -> str:
    """채팅 메시지 content -> 텍스트. 파일·이미지 파트는 그 자리에 PHOTO_MARKER로 남긴다
    (사진 자체는 image_path로 이번 턴에만 간다). Gradio 6은 왕복 후 content를
    [{"text": ..., "type": "text"}, {"file": ..., "type": "file"}] 로 돌려준다."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f"알 수 없는 메시지 content 형식: {type(content).__name__}")
    texts = []
    for part in content:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            texts.append(part["text"])
        elif isinstance(part, dict) and (part.get("type") == "file" or ("path" in part and "type" not in part)):
            texts.append(PHOTO_MARKER)
        elif isinstance(part, dict):
            raise ValueError(f"알 수 없는 메시지 파트 형식: keys={sorted(part)}")
        else:
            raise ValueError(f"알 수 없는 메시지 파트 형식: {type(part).__name__}")
    return "\n".join(texts)


def _convert_history(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    if not history:
        return []
    trimmed = history[-40:]
    result = []
    for m in trimmed:
        role = m.get("role")
        content = content_to_text(m.get("content"))
        if role in ("user", "assistant") and content.strip():
            result.append({"role": role, "content": content})
    return result


# ============================================================
# 답변 생성기
# ============================================================

class ThreeLayerAnswerGenerator(AnswerGenerator):

    def _build_user_content(self, query: str, rag_context: str,
                            realtime_context: str) -> str:
        parts = [query]
        ctx_parts = []
        if realtime_context:
            ctx_parts.append(f"[실시간 데이터] {realtime_context}")
        if rag_context:
            ctx_parts.append(f"[매뉴얼/뉴스] {rag_context}")
        if ctx_parts:
            parts.append("\n---참고 데이터---\n" + "\n".join(ctx_parts))
        return "\n".join(parts)

    def _call_llm(self, system_content: str, history_messages: List[Dict],
                  user_content: str, image_path: Optional[str] = None) -> str:
        messages = [{"role": "system", "content": system_content}]
        messages.extend(history_messages)

        has_image = bool(self.llm == "openai" and image_path and Path(image_path).exists())
        if has_image:
            import base64, mimetypes
            mime = mimetypes.guess_type(image_path)[0] or "image/jpeg"
            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": user_content},
                    {"type": "image_url",
                     "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            })
        else:
            messages.append({"role": "user", "content": user_content})

        if self.llm == "openai":
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=512,
                temperature=0.7,
            )
            return resp.choices[0].message.content
        else:
            non_system = [m for m in messages if m["role"] != "system"]
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=512,
                system=system_content,
                messages=non_system,
            )
            return resp.content[0].text

    def generate_threelayer(
        self,
        query: str,
        rag_results: List[Dict[str, Any]],
        mode: str = "query",
        user_info: str = "",
        realtime_context: str = "",
        history: Optional[List[Dict[str, str]]] = None,
        alert_context: str = "",
        scenario_key: str = "none",
        extra_situation: str = "",
        max_context_chars: int = 6000,
        image_path: Optional[str] = None,
        user_uploaded: bool = False,
    ) -> str:
        if self.client is None:
            return _mock_stepwise_answer(query, mode, user_info)

        system_content = build_system_prompt(scenario_key, mode, user_info, extra_situation)
        rag_context = self._build_context(rag_results, max_context_chars)
        user_content = self._build_user_content(query, rag_context, realtime_context)
        if user_uploaded:
            user_content = f"{USER_PHOTO_NOTE}\n{user_content}"
        history_messages = _convert_history(history)

        return self._call_llm(system_content, history_messages, user_content, image_path=image_path)

    def generate_threelayer_llamion(
        self,
        query: str,
        rag_results: List[Dict[str, Any]],
        mode: str = "query",
        user_info: str = "",
        realtime_context: str = "",
        image_path: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        alert_context: str = "",
        scenario_key: str = "none",
        extra_situation: str = "",
        max_context_chars: int = 6000,
    ) -> str:
        llamion = get_llamion_generator()
        if not llamion.is_available:
            logger.warning("Llamion not available, falling back to GPT")
            return self.generate_threelayer(
                query=query, rag_results=rag_results, mode=mode,
                user_info=user_info, realtime_context=realtime_context,
                history=history, alert_context=alert_context,
                scenario_key=scenario_key, extra_situation=extra_situation,
                max_context_chars=max_context_chars,
            )

        system_prompt = build_system_prompt(scenario_key, mode, user_info, extra_situation)
        rag_context = self._build_context(rag_results, max_context_chars)

        parts = [f"질문/상황: {query}"]
        if history:
            history_text = "\n".join(
                f"{'사용자' if m['role']=='user' else '챗봇'}: {content_to_text(m['content'])[:300]}"
                for m in history[-10:]
            )
            parts.insert(0, f"=== 이전 대화 ===\n{history_text}\n===")
        if realtime_context:
            parts.append(f"[실시간] {realtime_context}")
        if rag_context:
            parts.append(f"[매뉴얼/뉴스] {rag_context}")
        parts.append("자연스러운 대화체로 답변하세요. 태그나 레이어 라벨 없이.")

        return llamion.generate(
            query="\n\n".join(parts),
            image_path=image_path,
            system_prompt=system_prompt,
        )


def _mock_stepwise_answer(query: str, mode: str, user_info: str) -> str:
    now_short = datetime.now().strftime("%H:%M")
    if mode == "alert":
        return (
            f"{now_short} 기준, 3층 전기실에서 연기 센서가 감지되었습니다. "
            f"센서 2곳 동시 감지, 화재 여부 확인 중입니다. (Mock 응답)"
        )
    return (
        f"{now_short} 기준, 현재 위치 반경 내 공식 화재 발생 정보는 "
        f"확인되지 않았습니다. (Mock 응답)"
    )