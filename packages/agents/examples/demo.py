"""Agents demo: tools, approval gates, a manager with a worker, memory, and the limits.

    uv run python packages/agents/examples/demo.py             # memory goes to a temporary folder
    uv run python packages/agents/examples/demo.py data/demo   # or keep it in a folder

Offline. The model is a scripted stand-in that replies with fixed JSON in order, so
the demo shows what the runtime does with each reply, not real reasoning. Pass a real
LLM to `open_runtime` for that.
"""

import sys
import tempfile
from pathlib import Path

from swapkit.agents import AgentSpec, gates, memory_tools, open_runtime, runtimes, tool
from swapkit.core.llm import ScriptedLLM
from swapkit.memory import open_memory

root = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="agents-demo-"))

RATES = {("EUR", "INR"): 90.0, ("USD", "INR"): 84.0}


@tool
def convert(amount: float, source: str, target: str) -> str:
    """Convert money between currencies at a fixed rate."""
    if (source, target) not in RATES:
        raise ValueError(f"no rate for {source} to {target}")
    return f"{amount * RATES[(source, target)]:.0f} {target}"


@tool(needs_approval=True)
def send_email(to: str, body: str) -> str:
    """Send an email."""
    return f"email sent to {to}"


def show(result) -> None:
    for step in result.steps:
        print(f"  {step.agent:10} {step.kind:8} {step.content}")
    status = "finished" if result.finished else "stopped early"
    print(f"  -> {status}, answer from {result.agent}: {result.answer!r}")


def run(title, replies, team, section=None, task="do the task"):
    print(f"\n=== {title} ===")
    llm = ScriptedLLM(replies)
    result = open_runtime(section, llm=llm).run(task, team)
    show(result)
    return llm


helper = AgentSpec("helper", "You plan trips. Be brief.", [convert, send_email])

# 1. one agent, one tool call, then an answer
llm = run(
    "single agent: a tool call, then the answer",
    [
        '{"tool": "convert", "args": {"amount": 1200, "source": "EUR", "target": "INR"}}',
        '{"answer": "The 1200 EUR hotel costs about 108000 INR."}',
    ],
    [helper],
    task="How much is the 1200 EUR hotel in rupees?",
)
print("\n--- what the model is told (system prompt) ---")
print(llm.prompts[0][1])

# 2. the same request under three approval gates
email = '{"tool": "send_email", "args": {"to": "me@example.com", "body": "Trip booked"}}'
for title, section in [
    ("gate = deny (the default): the email is refused", None),
    (
        "gate = allowlist [send_email]: allowed",
        {"approval": {"backend": "allowlist", "allowlist": {"tools": ["send_email"]}}},
    ),
    (
        "gate = allowlist [convert]: send_email is not on the list",
        {"approval": {"backend": "allowlist", "allowlist": {"tools": ["convert"]}}},
    ),
]:
    run(title, [email, '{"answer": "done"}'], [helper], section)

print("\n=== gate = console: asks on the terminal (a scripted 'y' answers here) ===")


def ask(question: str) -> str:
    print(f"  {question}y")
    return "y"


console = runtimes.create(
    "single", llm=ScriptedLLM([email, '{"answer": "done"}']), gate=gates.create("console", ask=ask)
)
show(console.run("email me the booking", [helper]))

# 3. a manager hands a sub-task to a worker
team = [
    AgentSpec("manager", "Split the work and delegate. Answer the user at the end."),
    AgentSpec("money", "Do currency sums.", [convert], description="converts currencies"),
]
run(
    "runtime = handoff: a manager delegates to a worker",
    [
        '{"handoff": "money", "task": "convert 500 USD to INR"}',  # manager
        '{"tool": "convert", "args": {"amount": 500, "source": "USD", "target": "INR"}}',  # money
        '{"answer": "42000 INR"}',  # money
        '{"answer": "Your 500 USD budget is 42000 INR."}',  # manager
    ],
    team,
    {"runtime": "handoff"},
    task="What is my 500 USD budget in rupees?",
)

# 4. memory: one run saves a fact, a later run finds it
store = open_memory({"backend": "files", "files": {"directory": str(root / "memory")}})
assistant = AgentSpec("assistant", "Remember what matters.", memory_tools(store))
run(
    "memory tools, run 1: remember",
    [
        '{"tool": "remember", "args": {"fact": "Vegetarian, no mushrooms", "topic": "food"}}',
        '{"answer": "Noted."}',
    ],
    [assistant],
)
run(
    "memory tools, run 2 (a new run): recall",
    [
        '{"tool": "recall", "args": {"query": "vegetarian food"}}',
        '{"answer": "You are vegetarian and avoid mushrooms."}',
    ],
    [assistant],
)

# 5. what happens when things go wrong
run(
    "mistakes are reported back to the model, not raised",
    [
        '{"tool": "book_flight", "args": {}}',  # no such tool
        '{"tool": "convert", "args": {"amount": 10, "source": "GBP", "target": "INR"}}',  # no rate
        "Sorry, I could not convert GBP.",  # plain text counts as the answer
    ],
    [helper],
)
run(
    "max_steps = 2: a model that never answers is stopped",
    ['{"tool": "convert", "args": {"amount": 1, "source": "EUR", "target": "INR"}}'],
    [helper],
    {"runtime": {"backend": "single", "single": {"max_steps": 2}}},
)

print(f"\nmemory kept in {root}")
