"""Settings from a file, with environment overrides, that an app can also change and save.

    config = load_config("settings.toml")          # or .yaml / .yml / .json
    config.get("memory.backend")                     # "files"
    config.section("memory")                         # the whole [memory] table
    config.set("memory.backend", "sqlite")           # what a Settings page does
    config.save()                                    # writes the file back

Environment variables override the file. The prefix is SWAPKIT by default and a
double underscore separates levels:

    SWAPKIT__MEMORY__BACKEND=sqlite                  -> memory.backend = "sqlite"
    SWAPKIT__RAG__HYBRID__TOP_K=8                    -> rag.hybrid.top_k = 8

Values are read as JSON when they parse (numbers, true/false, lists), else as text.
Overrides apply to what you read, never to what `save` writes, so a temporary
override never ends up in the file.
"""

from __future__ import annotations

import copy
import json
import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_MISSING = object()


class Config(Mapping[str, Any]):
    def __init__(
        self,
        data: Mapping[str, Any] | None = None,
        path: str | Path | None = None,
        env_prefix: str | None = "SWAPKIT",
        environ: Mapping[str, str] | None = None,
    ):
        self.path = Path(path) if path else None
        self.env_prefix = env_prefix
        self._file = copy.deepcopy(dict(data or {}))  # what `save` writes
        self._environ = os.environ if environ is None else environ
        self._data: dict[str, Any] = {}
        self.refresh()

    # ------------------------------------------------------------ mapping api
    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"Config(path={str(self.path) if self.path else None!r}, keys={list(self._data)})"

    # ------------------------------------------------------------ dotted access
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, dotted: str) -> dict[str, Any]:
        """A table as a plain dict, or {} if it is missing."""
        found = self.get(dotted, _MISSING)
        if found is _MISSING:
            return {}
        if not isinstance(found, Mapping):
            raise TypeError(f"config key {dotted!r} is a value, not a table")
        return copy.deepcopy(dict(found))

    def set(self, dotted: str, value: Any) -> None:
        """Change a value; `save` writes it. Environment overrides still win on read."""
        _set(self._file, dotted.split("."), value)
        self.refresh()

    def unset(self, dotted: str) -> None:
        parts = dotted.split(".")
        node: Any = self._file
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                return
        if isinstance(node, dict):
            node.pop(parts[-1], None)
        self.refresh()

    def to_dict(self, with_overrides: bool = True) -> dict[str, Any]:
        return copy.deepcopy(self._data if with_overrides else self._file)

    def overrides(self) -> dict[str, Any]:
        """The values that came from the environment, as dotted keys."""
        found = {}
        if not self.env_prefix:
            return found
        start = f"{self.env_prefix}__"
        for name, raw in self._environ.items():
            if name.startswith(start) and len(name) > len(start):
                dotted = ".".join(p.lower() for p in name[len(start) :].split("__"))
                found[dotted] = _parse(raw)
        return found

    def refresh(self) -> None:
        """Re-apply environment overrides, e.g. after the environment changed."""
        data = copy.deepcopy(self._file)
        for dotted, value in sorted(self.overrides().items()):
            _set(data, dotted.split("."), value)
        self._data = data

    # ------------------------------------------------------------------ saving
    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else self.path
        if target is None:
            raise ValueError("this config has no file; pass a path to save()")
        suffix = target.suffix.lower()
        if suffix == ".toml":
            text = dumps_toml(self._file)
        elif suffix in (".yaml", ".yml"):
            text = _yaml().safe_dump(self._file, sort_keys=False)
        elif suffix == ".json":
            text = json.dumps(self._file, indent=2) + "\n"
        else:
            raise ValueError(f"cannot write config files of type {suffix!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(text)
        os.replace(temporary, target)
        self.path = target
        return target


def load_config(
    path: str | Path | None = None,
    defaults: Mapping[str, Any] | None = None,
    env_prefix: str | None = "SWAPKIT",
    environ: Mapping[str, str] | None = None,
) -> Config:
    """Read a TOML, YAML or JSON file over `defaults`. A missing file gives just the defaults."""
    data = copy.deepcopy(dict(defaults or {}))
    if path is not None and Path(path).exists():
        _merge(data, _read(Path(path)))
    return Config(data, path=path, env_prefix=env_prefix, environ=environ)


def _read(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".toml":
        return tomllib.loads(path.read_text())
    if suffix in (".yaml", ".yml"):
        return _yaml().safe_load(path.read_text()) or {}
    if suffix == ".json":
        return json.loads(path.read_text())
    raise ValueError(f"cannot read config files of type {suffix!r} (use .toml, .yaml or .json)")


def _yaml():
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError("YAML config needs PyYAML: install swapkit-core[yaml]") from error
    return yaml


def _merge(base: dict, extra: Mapping) -> None:
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def _set(data: dict, parts: list[str], value: Any) -> None:
    node = data
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = node[part] = {}
        node = child
    node[parts[-1]] = value


def _parse(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


# ----------------------------------------------------------------- toml writer
# tomllib only reads, so this writes the simple TOML that config files use:
# tables, strings, numbers, booleans and lists of those.


def dumps_toml(data: Mapping[str, Any]) -> str:
    lines: list[str] = []
    _write_table(lines, data, [])
    return "\n".join(lines).strip() + "\n"


def _write_table(lines: list[str], table: Mapping[str, Any], path: list[str]) -> None:
    values = {k: v for k, v in table.items() if not isinstance(v, Mapping)}
    tables = {k: v for k, v in table.items() if isinstance(v, Mapping)}
    if path and (values or not tables):
        lines.append("")
        lines.append(f"[{'.'.join(_key(p) for p in path)}]")
    for key, value in values.items():
        lines.append(f"{_key(key)} = {_value(value)}")
    for key, value in tables.items():
        _write_table(lines, value, [*path, key])


def _key(key: str) -> str:
    bare = key.replace("_", "").replace("-", "").isalnum() and key.isascii()
    return key if bare else json.dumps(key)


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_value(v) for v in value) + "]"
    if value is None:
        raise ValueError("TOML has no null; remove the key instead")
    raise TypeError(f"cannot write {type(value).__name__} to TOML")
