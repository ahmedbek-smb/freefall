from freefall.commands import NORM1000, PIXELS, model_space
from freefall.config import Config
from freefall.providers import Message, get_provider


def test_qwen_planner_uses_model_studio_with_thinking_off(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    p = get_provider("qwen:qwen4-max", Config())
    assert p.name == "qwen:qwen4-max"
    assert p.base_url == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    assert p.headers()["authorization"] == "Bearer sk-test"
    body = p.payload([Message("user", "hi")], (), 50)
    assert body["enable_thinking"] is False and body["model"] == "qwen4-max"


def test_qwen_coordinate_grid():
    assert model_space("qwen4-max") == NORM1000
    assert model_space("qwen3-vl-plus") == NORM1000
    assert model_space("qwen2.5-vl-72b-instruct") == PIXELS
