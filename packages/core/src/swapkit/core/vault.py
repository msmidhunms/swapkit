"""The vault: where secret values live, and the rule that they live nowhere else.

    vault = Vault("~/.config/myapp/vault.json")
    vault.set("MY_API_KEY", "...")             # a JSON file only you can read
    vault.load_into_environment()              # for the code that needs the key
    subprocess.run(..., env=vault.clean_env()) # but not for anything a model can steer
    vault.redact(text)                         # before text is saved, logged or shown
    vault.protect_logs()                       # and on every log line

`redact` replaces the stored values, and anything shaped like a well-known key, with a
marker. That is a safety net, not a guarantee: a key in an unfamiliar format that was
never stored in the vault can slip through.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path

NAME = re.compile(r"[A-Z][A-Z0-9_]{1,63}")
MAX_VALUE_CHARS = 4096
MIN_REDACTED_CHARS = 8  # shorter values would blank out ordinary words
MARKER = "[secret removed]"
# shapes of common keys, for ones that were never stored in a vault
SHAPES = re.compile(
    r"\bsk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}"
    r"|\b\d{8,10}:[A-Za-z0-9_-]{35}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r"|(?i:bearer)\s+[A-Za-z0-9._~+/=-]{24,}"
)

# path -> (modified time, values): every Vault on the same file reads it once per change
_cache: dict[str, tuple[int, dict[str, str]]] = {}


def redact_shapes(text: str) -> str:
    """Replace anything shaped like a well-known key. Needs no vault."""
    return SHAPES.sub(MARKER, text)


class Vault:
    """Secrets in one JSON file that only the owner can read."""

    def __init__(self, path: str | Path, known: Mapping[str, str] | None = None):
        self.path = Path(path).expanduser()
        # names the app knows how to use, with what each is for; treated as secret when set
        self.known = dict(known or {})

    # ------------------------------------------------------------ the values
    def names(self) -> list[str]:
        """The names of stored keys. Values are never listed."""
        return sorted(self._load())

    def get(self, name: str) -> str | None:
        """A stored value, for code that must use it. Never pass it to a model or a log."""
        return self._load().get(name)

    def set(self, name: str, value: str) -> None:
        if not NAME.fullmatch(name):
            raise ValueError("a name is capital letters, digits and underscores, such as MY_KEY")
        value = value.strip()
        if not value or len(value) > MAX_VALUE_CHARS:
            raise ValueError(f"a value is 1 to {MAX_VALUE_CHARS} characters")
        self._save({**self._load(), name: value})

    def delete(self, name: str) -> bool:
        values = dict(self._load())
        if name not in values:
            return False
        del values[name]
        self._save(values)
        return True

    # ------------------------------------------------------- keeping them in
    def redact(self, text: str) -> str:
        """Remove stored values, and anything shaped like a known key, from text."""
        for value in sorted(self._load().values(), key=len, reverse=True):
            if len(value) >= MIN_REDACTED_CHARS:
                text = text.replace(value, MARKER)
        return redact_shapes(text)

    def secret_names(self) -> set[str]:
        """Every variable name that holds a secret: the stored ones and the known ones."""
        return set(self._load()) | set(self.known)

    def clean_env(self, env: Mapping[str, str] | None = None) -> dict[str, str]:
        """A copy of the environment without any secret, for processes a model can steer."""
        secret = self.secret_names()
        return {k: v for k, v in (os.environ if env is None else env).items() if k not in secret}

    def load_into_environment(self) -> list[str]:
        """Put stored keys in this program's environment, without overriding what is set."""
        loaded = []
        for name, value in self._load().items():
            if name not in os.environ:
                os.environ[name] = value
                loaded.append(name)
        return loaded

    def protect_logs(self) -> None:
        """Redact every log line. Call after logging is configured."""
        protect_logs(self.redact)

    # ---------------------------------------------------------------- the file
    def _load(self) -> dict[str, str]:
        try:
            stamp = self.path.stat().st_mtime_ns
        except FileNotFoundError:
            return {}
        cached = _cache.get(str(self.path))
        if cached and cached[0] == stamp:
            return cached[1]
        values = json.loads(self.path.read_text())
        _cache[str(self.path)] = (stamp, values)
        return values

    def _save(self, values: dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        handle, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=".vault-")
        try:
            os.fchmod(handle, 0o600)  # before anything is written
            with os.fdopen(handle, "w") as out:
                json.dump(values, out)
            os.replace(temporary, self.path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        _cache.pop(str(self.path), None)


class RedactingFilter(logging.Filter):
    """Keeps secrets out of log lines and tracebacks."""

    def __init__(self, redact: Callable[[str], str] = redact_shapes):
        super().__init__()
        self.redact = redact

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = self.redact(record.getMessage()), ()
        if record.exc_info:
            record.exc_text = self.redact(logging.Formatter().formatException(record.exc_info))
            record.exc_info = None
        return True


def protect_logs(redact: Callable[[str], str] = redact_shapes) -> None:
    """Put a RedactingFilter on every handler of the root logger, once."""
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, RedactingFilter) for f in handler.filters):
            handler.addFilter(RedactingFilter(redact))
