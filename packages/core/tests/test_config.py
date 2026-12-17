import json

import pytest

from swapkit.core import load_config
from swapkit.core.config import dumps_toml


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_toml_dotted_access(tmp_path):
    path = write(
        tmp_path, "s.toml", '[memory]\nbackend = "files"\n[memory.files]\ndirectory = "d"\n'
    )
    config = load_config(path, environ={})
    assert config.get("memory.backend") == "files"
    assert config.section("memory")["files"] == {"directory": "d"}
    assert config.get("missing.key", 3) == 3
    assert config.section("nothing") == {}


def test_defaults_are_merged_under_the_file(tmp_path):
    path = write(tmp_path, "s.toml", '[memory]\nbackend = "sqlite"\n')
    config = load_config(path, defaults={"memory": {"backend": "files", "k": 5}}, environ={})
    assert config.section("memory") == {"backend": "sqlite", "k": 5}


def test_yaml_and_json(tmp_path):
    yaml_path = write(tmp_path, "s.yaml", "rag:\n  backend: bm25\n")
    json_path = write(tmp_path, "s.json", json.dumps({"rag": {"backend": "dense"}}))
    assert load_config(yaml_path, environ={}).get("rag.backend") == "bm25"
    assert load_config(json_path, environ={}).get("rag.backend") == "dense"


def test_env_overrides_win_but_are_not_saved(tmp_path):
    path = write(tmp_path, "s.toml", '[memory]\nbackend = "files"\n')
    env = {"SWAPKIT__MEMORY__BACKEND": "sqlite", "SWAPKIT__RAG__HYBRID__TOP_K": "8"}
    config = load_config(path, environ=env)
    assert config.get("memory.backend") == "sqlite"
    assert config.get("rag.hybrid.top_k") == 8
    config.save()
    assert load_config(path, environ={}).get("memory.backend") == "files"


def test_set_and_save_round_trip(tmp_path):
    path = write(tmp_path, "s.toml", '[memory]\nbackend = "files"\n')
    config = load_config(path, environ={})
    config.set("memory.backend", "sqlite")
    config.set("evals.backends", ["retrieval", "llm_judge"])
    config.set("voice.stt.whisper.model", "tiny")
    config.save()
    again = load_config(path, environ={})
    assert again.get("memory.backend") == "sqlite"
    assert again.get("evals.backends") == ["retrieval", "llm_judge"]
    assert again.get("voice.stt.whisper.model") == "tiny"


def test_toml_writer_handles_types():
    text = dumps_toml({"a": {"s": 'q"uote', "n": 1, "f": 0.5, "b": True, "l": [1, "x"]}})
    import tomllib

    assert tomllib.loads(text) == {"a": {"s": 'q"uote', "n": 1, "f": 0.5, "b": True, "l": [1, "x"]}}
    with pytest.raises(ValueError):
        dumps_toml({"a": None})


def test_unknown_file_type(tmp_path):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, "s.ini", "x"), environ={})
