"""Pick a backend by name.

Every swappable part (a memory store, a retriever, an evaluator, a speech-to-text
engine) has a `Registry`. A backend gets into a registry in one of two ways:

1. An entry point in the package's pyproject.toml, in the registry's group:

       [project.entry-points."swapkit.memory"]
       sqlite = "swapkit.memory.sqlite:SqliteMemory"

   Entry points are read without importing anything, so a backend with heavy
   optional dependencies (torch, ragas) costs nothing until it is picked.
   An app or a third-party package can add backends to any group the same way.

2. The `register` decorator, for a backend that lives in the app itself:

       @memories.register("redis")
       class RedisMemory: ...

A config section then picks one:

       [memory]
       backend = "sqlite"          # the one line to change

       [memory.sqlite]             # options for that backend only
       path = "data/memory.db"

Options for backends that are not picked are kept, so switching back is the
same one-line change.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any


class RegistryError(LookupError):
    """A backend name that no registry entry matches, or a bad config section."""


@dataclass(frozen=True)
class BackendInfo:
    """What a settings page needs to show one choice."""

    name: str
    summary: str
    options: dict[str, Any] = field(default_factory=dict)  # option name -> default (or None)
    source: str = ""  # "entry point" or "registered"


def _load(target: str) -> Any:
    module, _, attribute = target.partition(":")
    obj = importlib.import_module(module)
    for part in attribute.split(".") if attribute else []:
        obj = getattr(obj, part)
    return obj


def _summary(obj: Any) -> str:
    doc = inspect.getdoc(obj) or ""
    return doc.strip().splitlines()[0] if doc.strip() else ""


def _options(obj: Any) -> dict[str, Any]:
    try:
        signature = inspect.signature(obj)
    except TypeError, ValueError:
        return {}
    options = {}
    for name, param in signature.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD) or name == "self":
            continue
        options[name] = None if param.default is param.empty else param.default
    return options


class Registry[T]:
    """Named factories for one kind of backend.

    `kind` is a short label used in messages ("memory"). `group` is the
    entry-point group to search ("swapkit.memory"); it defaults to "swapkit." + kind.
    `protocol`, if given, is checked with isinstance after creation, so it should
    be a `typing.Protocol` marked `@runtime_checkable`.
    """

    def __init__(self, kind: str, group: str | None = None, protocol: type | None = None):
        self.kind = kind
        self.group = group or f"swapkit.{kind}"
        self.protocol = protocol
        self._registered: dict[str, Callable[..., T]] = {}

    # ------------------------------------------------------------------ adding
    def register(self, name: str, factory: Callable[..., T] | None = None):
        """Add a backend. Use as `@registry.register("name")` or call directly."""

        def add(target: Callable[..., T]) -> Callable[..., T]:
            self._registered[name] = target
            return target

        return add(factory) if factory is not None else add

    def unregister(self, name: str) -> None:
        self._registered.pop(name, None)

    # ----------------------------------------------------------------- finding
    def _entry_points(self) -> dict[str, Any]:
        return {ep.name: ep for ep in entry_points(group=self.group)}

    def names(self) -> list[str]:
        """Every backend that can be picked, sorted."""
        return sorted(set(self._entry_points()) | set(self._registered))

    def __contains__(self, name: object) -> bool:
        return name in self._registered or name in self._entry_points()

    def get(self, name: str) -> Callable[..., T]:
        """The factory for `name`, imported only now."""
        if name in self._registered:
            return self._registered[name]
        found = self._entry_points().get(name)
        if found is None:
            choices = ", ".join(self.names()) or "none installed"
            raise RegistryError(f"no {self.kind} backend named {name!r} (choices: {choices})")
        try:
            return found.load()
        except ImportError as error:
            raise RegistryError(
                f"{self.kind} backend {name!r} needs a package that is not installed: {error}. "
                "Install the package extra for it (see the package README)."
            ) from error

    def info(self, name: str, load: bool = True) -> BackendInfo:
        """Summary and options of one backend. `load=False` avoids importing it."""
        source = "registered" if name in self._registered else "entry point"
        if not load and name not in self._registered:
            return BackendInfo(name, "", {}, source)
        try:
            factory = self.get(name)
        except RegistryError as error:
            return BackendInfo(name, f"unavailable: {error}", {}, source)
        return BackendInfo(name, _summary(factory), _options(factory), source)

    def describe(self, load: bool = True) -> list[BackendInfo]:
        """Every choice, for a settings page or `--help` text."""
        return [self.info(name, load) for name in self.names()]

    # ---------------------------------------------------------------- creating
    def create(self, name: str, /, **options: Any) -> T:
        instance = self.get(name)(**options)
        if self.protocol is not None and not isinstance(instance, self.protocol):
            raise RegistryError(
                f"{self.kind} backend {name!r} does not implement {self.protocol.__name__}"
            )
        return instance

    def from_config(self, section: Mapping[str, Any] | str, /, **extra: Any) -> T:
        """Create the backend a config section picks.

        `section` is either a name ("sqlite") or a mapping with a `backend` key.
        Options come from the sub-table named after the backend, then `extra`
        (which wins). Values may use `{name}` placeholders filled from `extra`'s
        string values, e.g. a per-agent path "data/{agent}/memory".
        """
        if isinstance(section, str):
            name, options = section, {}
        else:
            name = section.get("backend")
            if not isinstance(name, str) or not name:
                raise RegistryError(f"{self.kind} config needs a 'backend' name")
            options = dict(section.get(name) or {})
        placeholders = {k: v for k, v in extra.items() if isinstance(v, str)}
        options = {k: _fill(v, placeholders) for k, v in options.items()}
        accepted = _options(self.get(name))
        takes_kwargs = _takes_kwargs(self.get(name))
        for key, value in extra.items():
            if key in accepted or takes_kwargs:
                options[key] = value
        return self.create(name, **options)


def _takes_kwargs(obj: Any) -> bool:
    try:
        return any(p.kind is p.VAR_KEYWORD for p in inspect.signature(obj).parameters.values())
    except TypeError, ValueError:
        return False


def _fill(value: Any, placeholders: dict[str, str]) -> Any:
    if isinstance(value, str) and "{" in value and placeholders:
        try:
            return value.format(**placeholders)
        except KeyError, IndexError, ValueError:
            return value
    return value


def load_object(target: str) -> Any:
    """Import "package.module:attribute", for config values that name code."""
    return _load(target)
