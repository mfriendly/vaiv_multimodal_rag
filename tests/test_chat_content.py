"""채팅 메시지 content -> LLM 입력 텍스트 변환 (네트워크 없음).
Gradio 형식 입력은 설치된 gr.Chatbot의 postprocess -> preprocess 왕복으로 만든다."""

import base64
import mimetypes
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from answer_generator import (
    PHOTO_MARKER, USER_PHOTO_NOTE, ThreeLayerAnswerGenerator, _convert_history, content_to_text,
)

# Chatbot.postprocess는 파일 경로가 실재해야 한다. 내용은 쓰지 않으므로 이 파일을 쓴다.
PHOTO = str(Path(__file__).resolve())


def _gradio_roundtrip(history):
    chatbot = gr.Chatbot()
    return chatbot.preprocess(chatbot.postprocess(history))


def test_plain_string():
    assert content_to_text("엘리베이터 사용을 중지하세요.") == "엘리베이터 사용을 중지하세요."
    assert content_to_text(None) == ""


def test_gradio_text_parts():
    roundtrip = _gradio_roundtrip([{"role": "assistant", "content": "엘리베이터 사용을 중지하세요."}])
    parts = roundtrip[0]["content"]
    assert parts == [{"text": "엘리베이터 사용을 중지하세요.", "type": "text"}]
    assert content_to_text(parts) == "엘리베이터 사용을 중지하세요."
    two = [{"text": "무슨 일이에요?", "type": "text"}, {"text": "지금 어디로 가야 해요?", "type": "text"}]
    assert content_to_text(two) == "무슨 일이에요?\n지금 어디로 가야 해요?"


def test_respond_image_shape():
    assert content_to_text([{"path": PHOTO}, "무슨 일이에요?"]) == f"{PHOTO_MARKER}\n무슨 일이에요?"
    roundtrip = _gradio_roundtrip([{"role": "user", "content": [{"path": PHOTO}, "무슨 일이에요?"]}])
    parts = roundtrip[0]["content"]
    assert [p["type"] for p in parts] == ["file", "text"]
    assert content_to_text(parts) == f"{PHOTO_MARKER}\n무슨 일이에요?"


def test_unknown_part_raises():
    with pytest.raises(ValueError, match="component"):
        content_to_text([{"type": "component", "component": "plot", "value": None}])


def test_convert_history_gradio_format():
    history = [
        {"role": "assistant", "content": "**긴급 알림**\n\n정보대학원 지하2층에서 연기 센서가 감지되었습니다."},
        {"role": "user", "content": "무슨 일이에요?"},
        {"role": "assistant", "content": "현재 지하2층에 계신 경우, 연기가 복도로 퍼질 수 있습니다."},
        {"role": "user", "content": [{"path": PHOTO}, "이거 진짜예요? 오작동 아니에요?"]},
    ]
    converted = _convert_history(_gradio_roundtrip(history))
    assert [m["role"] for m in converted] == ["assistant", "user", "assistant", "user"]
    for m in converted:
        assert isinstance(m["content"], str)
        assert "{'text'" not in m["content"]
        assert "'type':" not in m["content"]
    assert converted[2]["content"] == "현재 지하2층에 계신 경우, 연기가 복도로 퍼질 수 있습니다."
    assert converted[3]["content"] == f"{PHOTO_MARKER}\n이거 진짜예요? 오작동 아니에요?"


class _RecordingCompletions:
    """OpenAI chat.completions 대역. 받은 messages만 기록하고 네트워크는 쓰지 않는다."""

    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs["messages"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="사진에는 연기가 보여요."))])


@pytest.fixture
def app_turn(monkeypatch):
    """app.respond를 가짜 OpenAI 클라이언트로 돌린다. RAG·실시간 데이터는 끈다."""
    had_key = "OPENAI_API_KEY" in os.environ
    import app
    if not had_key:
        os.environ.pop("OPENAI_API_KEY", None)
    completions = _RecordingCompletions()
    gen = ThreeLayerAnswerGenerator.__new__(ThreeLayerAnswerGenerator)
    gen.llm, gen.model = "openai", "gpt-test"
    gen.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(app, "answer_gen", gen)
    monkeypatch.setattr(app, "chatbot_searcher", None)
    monkeypatch.setitem(app._chat_start_time, "t", None)

    def turn(text, history, image_path=None):
        history, _ = app.respond(text, history, "query", "user_005", "none", False,
                                 "q_nearby_fire", "GPT", [], image_path)
        return history, completions.calls[-1]

    return app, turn


def _image_urls(message):
    content = message["content"]
    return [p["image_url"]["url"] for p in content if p.get("type") == "image_url"] if isinstance(content, list) else []


def _text_of(message):
    content = message["content"]
    return content if isinstance(content, str) else "\n".join(p["text"] for p in content if p.get("type") == "text")


def test_upload_turn_has_note_and_image(app_turn):
    _, turn = app_turn
    _, messages = turn("무슨 상황?", [], image_path=PHOTO)
    last = messages[-1]
    assert last["role"] == "user"
    assert _text_of(last).startswith(USER_PHOTO_NOTE + "\n무슨 상황?")
    mime = mimetypes.guess_type(PHOTO)[0] or "image/jpeg"
    b64 = base64.b64encode(Path(PHOTO).read_bytes()).decode("utf-8")
    assert _image_urls(last) == [f"data:{mime};base64,{b64}"]


def test_next_turn_history_keeps_marker(app_turn):
    _, turn = app_turn
    history, _ = turn("무슨 상황?", [], image_path=PHOTO)
    _, messages = turn("사진 봤니?", _gradio_roundtrip(history))
    earlier_user = [m for m in messages[1:-1] if m["role"] == "user"]
    assert earlier_user[0]["content"] == f"{PHOTO_MARKER}\n무슨 상황?"
    assert USER_PHOTO_NOTE not in _text_of(messages[-1])


def test_no_upload_turn_has_no_note(app_turn):
    app, turn = app_turn
    _, messages = turn("근처에 화재 났어?", [])
    last = messages[-1]
    assert USER_PHOTO_NOTE not in _text_of(last)
    default = app.PROJECT_DIR / app.CHATBOT_SCENARIOS["q_nearby_fire"]["image_path"]
    assert bool(_image_urls(last)) == default.exists()
