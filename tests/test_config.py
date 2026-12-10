"""models.yaml validation: clear errors that name the file, the entry and the field."""
import pytest

from app.config import ConfigError, load_models

GOOD = ("{id: m1, api: openai, base_url: http://x/v1, api_key_env: K, model: m,"
        " price_per_million_tokens: {input: 1, output: 2}, limits: {requests_per_minute: 30, tokens_per_minute: 8000}}")


def write(tmp_path, entry):
    p = tmp_path / "models.yaml"
    p.write_text(f"models:\n  - {entry}\n")
    return p


def test_valid_config_loads(tmp_path):
    assert list(load_models(write(tmp_path, GOOD))) == ["m1"]


@pytest.mark.parametrize("bad, expected", [
    (GOOD.replace(" price_per_million_tokens: {input: 1, output: 2},", ""), "missing required field(s): price_per_million_tokens"),
    (GOOD.replace("output: 2", "out: 2"), "missing required field(s): price_per_million_tokens.output"),
    (GOOD.replace(" tokens_per_minute: 8000", " tpm: 8000"), "limits.tokens_per_minute"),
    (GOOD.replace("input: 1", "input: -1"), "price_per_million_tokens.input: Input should be greater than or equal to 0"),
    (GOOD.replace("requests_per_minute: 30", "requests_per_minute: 0"), "limits.requests_per_minute: Input should be greater than 0"),
    (GOOD.replace("api: openai", "api: gemini"), "api: Input should be 'openai' or 'anthropic'"),
])
def test_bad_entries_name_the_model_and_field(tmp_path, bad, expected):
    with pytest.raises(ConfigError) as e:
        load_models(write(tmp_path, bad))
    assert "model 'm1'" in str(e.value) and expected in str(e.value) and "models.yaml" in str(e.value)


def test_duplicates_and_empty_files(tmp_path):
    p = tmp_path / "models.yaml"
    p.write_text(f"models:\n  - {GOOD}\n  - {GOOD}\n")
    with pytest.raises(ConfigError, match="duplicate model id"):
        load_models(p)
    p.write_text("models: []\n")
    with pytest.raises(ConfigError, match="no models configured"):
        load_models(p)


def test_shipped_config_is_valid():
    from app.config import ROOT
    assert load_models(ROOT / "config/models.yaml")


def test_cli_prints_one_line_and_exits_2(tmp_path, monkeypatch, capsys):
    from app import cli
    from app.config import load_settings
    bad = write(tmp_path, GOOD.replace("input: 1", "input: -1"))
    monkeypatch.setattr(cli, "settings", lambda: load_settings().model_copy(update={"models_path": bad}))
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("server must not start"))
    with pytest.raises(SystemExit) as e:
        cli.serve_main()
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("config error: ") and "price_per_million_tokens.input" in err and "Traceback" not in err
