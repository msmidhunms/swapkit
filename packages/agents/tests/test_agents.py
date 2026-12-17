import pytest

from swapkit.agents import (
    AgentSpec,
    Runtime,
    Tool,
    gates,
    memory_tools,
    open_runtime,
    runtimes,
    tool,
)
from swapkit.agents.base import ToolCall
from swapkit.core.llm import ScriptedLLM


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@tool(needs_approval=True)
def send_email(to: str, body: str) -> str:
    """Send an email."""
    return f"sent to {to}"


def run(replies, section=None, team=None):
    llm = ScriptedLLM(replies)
    runtime = open_runtime(section or {}, llm=llm)
    result = runtime.run("do it", team or [AgentSpec("helper", "Be brief.", [add, send_email])])
    return result, llm


def test_registries():
    assert {"single", "handoff"} <= set(runtimes.names())
    assert {"auto", "deny", "allowlist", "console"} <= set(gates.names())


def test_tool_decorator_reads_the_function():
    assert add.name == "add" and add.description == "Add two numbers."
    assert add.parameters == {"a": "int", "b": "int"}
    assert send_email.needs_approval and "asks the user first" in send_email.spec()


def test_tool_call_then_answer():
    result, llm = run(['{"tool": "add", "args": {"a": 2, "b": 3}}', '{"answer": "5"}'])
    assert result.answer == "5" and result.finished
    assert [s.kind for s in result.steps] == ["tool", "result", "answer"]
    assert "Result: 5" in llm.prompts[1][0]
    system = llm.prompts[0][1]
    assert "add(a: int, b: int)" in system and '{"answer"' in system


def test_plain_text_reply_is_the_answer():
    result, _ = run(["Just the answer."])
    assert result.answer == "Just the answer."


def test_gate_denies_by_default():
    result, llm = run(
        ['{"tool": "send_email", "args": {"to": "x", "body": "y"}}', '{"answer": "ok"}']
    )
    assert [s.kind for s in result.steps] == ["denied", "answer"]
    assert "did not approve" in llm.prompts[1][0]


def test_allowlist_gate_from_config():
    section = {"approval": {"backend": "allowlist", "allowlist": {"tools": ["send_email"]}}}
    result, _ = run(
        ['{"tool": "send_email", "args": {"to": "x", "body": "y"}}', '{"answer": "ok"}'], section
    )
    assert result.steps[1].content == "sent to x"


def test_console_gate():
    gate = gates.create("console", ask=lambda q: "y")
    assert gate.approve(ToolCall("a", "send_email", {}))
    assert not gates.create("console", ask=lambda q: "").approve(ToolCall("a", "t", {}))


def test_unknown_tool_and_failing_tool_are_reported():
    def boom():
        raise RuntimeError("nope")

    team = [AgentSpec("helper", "x", [Tool("boom", "fails", boom)])]
    result, llm = run(
        ['{"tool": "missing"}', '{"tool": "boom", "args": {}}', '{"answer": "done"}'], team=team
    )
    kinds = [s.kind for s in result.steps]
    assert kinds == ["error", "tool", "error", "answer"]
    assert "boom failed" in llm.prompts[2][0]


def test_max_steps():
    section = {"runtime": {"backend": "single", "single": {"max_steps": 2}}}
    result, _ = run(['{"tool": "add", "args": {"a": 1, "b": 1}}'], section)
    assert not result.finished and result.answer == ""


def test_handoff_runtime_delegates_to_a_worker():
    team = [
        AgentSpec("manager", "Plan and delegate."),
        AgentSpec("mathy", "Do sums.", [add], description="adds numbers"),
    ]
    replies = [
        '{"handoff": "mathy", "task": "add 2 and 2"}',  # manager
        '{"tool": "add", "args": {"a": 2, "b": 2}}',  # worker
        '{"answer": "4"}',  # worker
        '{"answer": "The worker says 4"}',  # manager
    ]
    section = {"runtime": "handoff"}
    result, llm = run(replies, section, team)
    assert result.answer == "The worker says 4" and result.agent == "manager"
    assert [s.kind for s in result.steps][:2] == ["handoff", "tool"]
    assert "mathy: adds numbers" in llm.prompts[0][1]
    assert "Result: 4" in llm.prompts[3][0]


def test_switching_runtime_is_one_line():
    section = {"runtime": {"backend": "single"}}
    assert type(open_runtime(section, ScriptedLLM())).__name__ == "SingleAgentRuntime"
    section["runtime"]["backend"] = "handoff"
    made = open_runtime(section, ScriptedLLM())
    assert type(made).__name__ == "HandoffRuntime" and isinstance(made, Runtime)


def test_memory_tools_work_with_any_store():
    class Store:
        def __init__(self):
            self.saved = []

        def save(self, text, topic="general"):
            self.saved.append((topic, text))

        def search(self, query, k=5):
            from types import SimpleNamespace

            return [SimpleNamespace(topic=t, text=x) for t, x in self.saved if query in x]

    store = Store()
    remember, recall = memory_tools(store)
    assert remember(fact="likes tea", topic="drinks") == "saved to drinks"
    assert recall(query="tea") == "- [drinks] likes tea"
    assert recall(query="coffee") == "nothing found"


def test_empty_team():
    with pytest.raises(ValueError):
        open_runtime({}, ScriptedLLM()).run("x", [])
