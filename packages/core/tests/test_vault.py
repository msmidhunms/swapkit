import logging
import os
import stat

import pytest

from swapkit.core import Vault
from swapkit.core.vault import MARKER, RedactingFilter, protect_logs, redact_shapes

KEY = "sk-fake-0123456789abcdefABCD"


@pytest.fixture
def vault(tmp_path):
    return Vault(tmp_path / "private" / "vault.json", known={"BOT_TOKEN": "the bot's token"})


def test_values_are_kept_in_a_file_only_the_owner_can_read(vault):
    vault.set("MY_KEY", "  correct-horse-battery  ")
    assert vault.get("MY_KEY") == "correct-horse-battery" and vault.names() == ["MY_KEY"]
    assert stat.S_IMODE(vault.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(vault.path.parent.stat().st_mode) == 0o700
    assert vault.delete("MY_KEY") and not vault.delete("MY_KEY") and vault.get("MY_KEY") is None


@pytest.mark.parametrize(
    "name, value",
    [("my_key", "x"), ("1KEY", "x"), ("K", "x"), ("MY_KEY", "  "), ("MY_KEY", "x" * 4097)],
)
def test_bad_names_and_values_are_refused(vault, name, value):
    with pytest.raises(ValueError):
        vault.set(name, value)
    assert not vault.path.exists()


def test_another_vault_on_the_same_file_sees_a_change(vault):
    vault.set("A_KEY", "first-value-123")
    other = Vault(vault.path)
    assert other.get("A_KEY") == "first-value-123"
    other.set("A_KEY", "second-value-456")
    assert vault.get("A_KEY") == "second-value-456"


def test_redact_removes_stored_values_and_key_shapes_but_not_short_words(vault):
    vault.set("ODD_KEY", "not-a-known-shape")
    vault.set("SHORT", "abc")
    text = vault.redact(f"odd not-a-known-shape, shaped {KEY}, short abc")
    assert text == f"odd {MARKER}, shaped {MARKER}, short abc"
    assert redact_shapes(f"x {KEY}") == f"x {MARKER}" and redact_shapes("plain") == "plain"


def test_stored_and_known_names_stay_out_of_child_processes(vault, monkeypatch):
    vault.set("MY_KEY", "correct-horse-battery")
    monkeypatch.setenv("BOT_TOKEN", "set-by-the-user")
    monkeypatch.delenv("MY_KEY", raising=False)
    assert vault.load_into_environment() == ["MY_KEY"]
    assert os.environ["MY_KEY"] == "correct-horse-battery"
    assert vault.load_into_environment() == []  # never overrides
    clean = vault.clean_env()
    assert "PATH" in clean and not {"MY_KEY", "BOT_TOKEN"} & set(clean)
    assert vault.clean_env({"A": "1", "MY_KEY": "x"}) == {"A": "1"}
    monkeypatch.delenv("MY_KEY")


def test_log_lines_and_tracebacks_are_redacted(vault, caplog):
    vault.set("ODD_KEY", "not-a-known-shape")
    record = logging.LogRecord("t", logging.ERROR, "f", 1, "got %s", ("not-a-known-shape",), None)
    try:
        raise RuntimeError(KEY)
    except RuntimeError:
        import sys

        record.exc_info = sys.exc_info()
    RedactingFilter(vault.redact).filter(record)
    assert record.getMessage() == f"got {MARKER}" and KEY not in record.exc_text


def test_protect_logs_adds_one_filter_per_handler():
    handler = logging.StreamHandler()
    logging.getLogger().addHandler(handler)
    try:
        protect_logs()
        protect_logs()
        assert sum(isinstance(f, RedactingFilter) for f in handler.filters) == 1
    finally:
        logging.getLogger().removeHandler(handler)
