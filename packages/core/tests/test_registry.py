from typing import Protocol, runtime_checkable

import pytest

from swapkit.core import Registry, RegistryError, llms
from swapkit.core.llm import ScriptedLLM, ask_json, extract_json


@runtime_checkable
class Greeter(Protocol):
    def greet(self, name: str) -> str: ...


def make_registry():
    greeters = Registry("greeter", protocol=Greeter)

    @greeters.register("plain")
    class Plain:
        """Says hello."""

        def __init__(self, word: str = "hello"):
            self.word = word

        def greet(self, name):
            return f"{self.word} {name}"

    @greeters.register("per_user")
    class PerUser:
        def __init__(self, path: str):
            self.path = path

        def greet(self, name):
            return self.path

    return greeters


def test_pick_by_name_and_switch_by_config():
    greeters = make_registry()
    section = {"backend": "plain", "plain": {"word": "hi"}, "per_user": {"path": "p"}}
    assert greeters.from_config(section).greet("M") == "hi M"
    section["backend"] = "per_user"  # the one-line change
    assert greeters.from_config(section).greet("M") == "p"


def test_placeholders_and_extra_options():
    greeters = make_registry()
    section = {"backend": "per_user", "per_user": {"path": "data/{agent}/memory"}}
    assert greeters.from_config(section, agent="planner").greet("x") == "data/planner/memory"
    # extras the backend does not take are only used for placeholders
    assert greeters.from_config("plain", agent="planner").greet("x") == "hello x"


def test_unknown_backend_lists_choices():
    with pytest.raises(RegistryError, match="per_user, plain"):
        make_registry().create("nope")


def test_protocol_is_checked():
    greeters = make_registry()
    greeters.register("broken", lambda: object())
    with pytest.raises(RegistryError, match="does not implement"):
        greeters.create("broken")


def test_describe_for_a_settings_page():
    info = {i.name: i for i in make_registry().describe()}
    assert info["plain"].summary == "Says hello."
    assert info["plain"].options == {"word": "hello"}
    assert info["per_user"].options == {"path": None}


def test_missing_backend_name():
    with pytest.raises(RegistryError, match="backend"):
        make_registry().from_config({"plain": {}})


def test_builtin_llms_come_from_entry_points():
    assert {"echo", "scripted", "openai_compat", "anthropic"} <= set(llms.names())
    llm = llms.from_config({"backend": "scripted", "scripted": {"replies": ["a", "b"]}})
    assert [llm.complete("x"), llm.complete("y"), llm.complete("z")] == ["a", "b", "b"]
    assert llms.create("echo").complete("hi") == "echo: hi"


def test_extract_json():
    assert extract_json('Sure:\n```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        extract_json("no json here")
    assert isinstance(ScriptedLLM(), ScriptedLLM)


def _positive(plan: dict) -> int:
    if not isinstance(plan.get("n"), int) or plan["n"] < 1:
        raise ValueError('"n" must be a positive whole number')
    return plan["n"]


def test_ask_json_retries_with_the_reason_and_returns_what_the_check_gives():
    llm = ScriptedLLM(["no json here", '{"n": 0}', 'Sure: {"n": 3}'])
    assert ask_json(llm, "Pick", _positive, system="JSON only", attempts=3) == 3
    (first, system), (second, _), (third, _) = llm.prompts
    assert first == "Pick" and system == "JSON only"
    assert "rejected: no JSON object found" in second
    assert third.startswith("Pick\n") and '"n" must be a positive' in third


def test_ask_json_gives_up_after_the_attempts():
    llm = ScriptedLLM(['{"n": -1}'])
    with pytest.raises(ValueError, match='model reply invalid: "n" must be'):
        ask_json(llm, "Pick", _positive)
    assert len(llm.prompts) == 2
