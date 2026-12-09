from app.config import ModelConfig, load_selection
from eval.runner import JudgePanel


def _m(id, model, **kw):
    return ModelConfig(id=id, api="openai", base_url="http://x/v1", model=model, **kw)


def test_family_defaults_to_vendor_prefix():
    assert _m("a", "nvidia/nemotron-3-ultra").family_name == "nvidia"
    assert _m("b", "gemini-3.5-flash").family_name == "gemini"
    assert _m("c", "openai/gpt-oss-120b", family="gpt-oss").family_name == "gpt-oss"


def test_judge_does_not_grade_its_own_family():
    panel = JudgePanel(primary="super", alternate="other",
                       families={"super": "nemotron", "ultra": "nemotron", "other": "minimax"})
    assert panel.pick("ultra") == "other"     # Nemotron answer -> graded by the non-Nemotron judge
    assert panel.pick("super") == "other"
    assert panel.pick("other") == "super"     # everything else -> the primary judge
    assert panel.pick(None) == "super"
    assert JudgePanel(primary="super", families={"super": "n", "ultra": "n"}).pick("ultra") == "super"


def test_judge_only_models_are_never_serving_fallbacks(tmp_path):
    models = {"a": _m("a", "a", price_per_million_tokens={"input": 1, "output": 1}),
              "j": _m("j", "j", judge_only=True, price_per_million_tokens={"input": 9, "output": 9})}
    sel = load_selection(tmp_path / "none.yaml", models, ["understand", "draft"])
    assert all(s.chain == ["a"] for s in sel.values())
