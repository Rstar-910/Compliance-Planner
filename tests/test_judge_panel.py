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


def _panel_cfg(tmp_path, judge="cfg-judge", alternate="cfg-alt"):
    p = tmp_path / "pipeline.yaml"
    p.write_text(f"judge: {{model: {judge}, alternate: {alternate}}}\n")
    return p


def test_configured_judge_that_cannot_run_is_replaced_with_a_note(tmp_path, monkeypatch, caplog):
    import pytest

    from app.cli import _judge_panel
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    price = {"price_per_million_tokens": {"input": 1, "output": 1}}
    models = {"cheap": _m("cheap", "a/cheap", **price),
              "strong": _m("strong", "b/strong", price_per_million_tokens={"input": 5, "output": 20}),
              "cfg-alt": _m("cfg-alt", "c/alt", api_key_env="NO_SUCH_KEY", **price)}
    # the reviewer's models.yaml lacks our judge and the alternate has no key: the run still starts
    panel = _judge_panel(models, _panel_cfg(tmp_path), None, None)
    assert panel.primary == "strong" and panel.alternate is None
    assert "'cfg-judge' is not in models.yaml" in panel.note and "NO_SUCH_KEY not set" in panel.note
    assert "grades instead" in caplog.text                          # said out loud, not silent
    # a usable judge_only model (configured as a judge) is preferred over pipeline models
    models["j"] = _m("j", "d/judge", judge_only=True, **price)
    assert _judge_panel(models, _panel_cfg(tmp_path), None, None).primary == "j"
    # a judge the user names explicitly must be usable: no silent substitution
    with pytest.raises(SystemExit):
        _judge_panel(models, _panel_cfg(tmp_path), "cfg-alt", None)
    # the configured judge, when usable, is used as is, with no note
    ok = _judge_panel(models, _panel_cfg(tmp_path, judge="cheap", alternate="strong"), None, None)
    assert (ok.primary, ok.alternate, ok.note) == ("cheap", "strong", "")
