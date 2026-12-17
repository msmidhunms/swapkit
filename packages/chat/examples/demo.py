"""Chat demo: a conversation, a tool call and token counts.

    uv run python packages/chat/examples/demo.py                    # offline
    uv run python packages/chat/examples/demo.py claude_cli haiku   # your Claude login
    uv run python packages/chat/examples/demo.py codex_cli          # your Codex login

Offline, `openai_compat` talks to a small scripted server started here, so the replies
show the plumbing, not a real model. The other two send real messages on your plan.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from swapkit.chat import Tools, chats, open_chat


def conversation(chat) -> None:
    first = chat.run("My dog is called Biscuit. Just say ok.", system="Be brief.")
    print(f"reply  : {first.text}")
    second = chat.run("What is my dog called?", session_id=first.session_id)
    print(f"reply  : {second.text}")
    print(f"tokens : {second.input_tokens} in, {second.output_tokens} out")


print(f"backends: {', '.join(chats.names())}")
if len(sys.argv) > 1:
    name, model = sys.argv[1], sys.argv[2:3]
    print(f"\n=== {name}: a conversation ===")
    conversation(open_chat(name, **({"model": model[0]} if model else {})))
    sys.exit()


class ScriptedServer(BaseHTTPRequestHandler):
    """Answers like an OpenAI-compatible API, from what it finds in the messages."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        last, said = body["messages"][-1], json.dumps(body["messages"])
        message = {"role": "assistant", "content": "ok"}
        if last["role"] == "tool":
            message["content"] = f"It is {last['content']}."
        elif "weather" in last["content"]:
            function = {"name": "weather", "arguments": '{"city": "Kochi"}'}
            message = {"role": "assistant", "tool_calls": [{"id": "1", "function": function}]}
        elif "What is my dog called" in last["content"]:
            message["content"] = "Biscuit" if "called Biscuit" in said else "I don't know"
        usage = {"prompt_tokens": len(said) // 4, "completion_tokens": 3}
        data = json.dumps({"choices": [{"message": message}], "usage": usage}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


server = HTTPServer(("127.0.0.1", 0), ScriptedServer)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}/v1"
chat = open_chat(
    {"backend": "openai_compat", "openai_compat": {"model": "scripted", "base_url": url}}
)

print("\n=== a conversation: the second turn knows the first ===")
conversation(chat)

print("\n=== the same question in a new conversation ===")
print(f"reply  : {chat.run('What is my dog called?').text}")


def weather(name: str, arguments: str) -> str:
    print(f"tool   : {name}({arguments})")
    return f"29 degrees in {json.loads(arguments)['city']}"


schema = {
    "name": "weather",
    "description": "The weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}
tools = Tools(functions=[{"type": "function", "function": schema}], call=weather)
print("\n=== a tool call ===")
print(f"reply  : {chat.run('How is the weather in Kochi?', tools=tools).text}")
