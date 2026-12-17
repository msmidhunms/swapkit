"""The demo app runs offline, and one settings line switches each backend."""

import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import app  # noqa: E402


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # app.py changes directory to the settings file's folder
    path = tmp_path / "settings.toml"
    shutil.copy(HERE / "settings.toml", path)
    shutil.copy(HERE / "testset.jsonl", tmp_path / "testset.jsonl")
    return path


def run(settings, *args):
    return app.main(["--settings", str(settings), *args])


def test_backends_lists_every_choice(settings, capsys):
    run(settings, "backends")
    out = capsys.readouterr().out
    assert "memory.backend = files" in out and "sqlite" in out and "rule_based" in out


@pytest.mark.parametrize("memory", ["files", "sqlite"])
@pytest.mark.parametrize("retriever", ["bm25", "dense", "hybrid"])
def test_ask_with_each_backend(settings, capsys, memory, retriever):
    run(settings, "set", "memory.backend", memory)
    run(settings, "set", "rag.backend", retriever)
    capsys.readouterr()
    run(settings, "ask", "Which embedder works offline with no download?")
    out = capsys.readouterr().out
    assert "hashing" in out
    assert f"memory: {memory}, rag: {retriever}" in out


def test_environment_overrides_without_saving(settings, capsys, monkeypatch):
    monkeypatch.setenv("SWAPKIT__MEMORY__BACKEND", "sqlite")
    run(settings, "ask", "Which approval gate is the default?")
    assert "memory: sqlite" in capsys.readouterr().out
    assert 'backend = "files"' in settings.read_text()


def test_eval_and_voice(settings, capsys):
    run(settings, "eval")
    assert "retrieval.hit_at_k" in capsys.readouterr().out
    run(settings, "voice")
    assert "answered: True" in capsys.readouterr().out
