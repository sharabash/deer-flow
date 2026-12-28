"""A chat led by a program on the user's machine: the real model class and agent graph against a scripted HTTP server."""

import http.server
import json
import threading

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from deerflow.config.app_config import AppConfig
from deerflow.models.factory import create_chat_model


@pytest.fixture
def machine():
    """Answers each call with the next scripted result, and records what it was asked."""

    class Machine(http.server.BaseHTTPRequestHandler):
        asked: list[dict] = []
        script: list[tuple[str, bool]] = []

        def log_message(self, *_):
            pass

        def do_POST(self):
            message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            Machine.asked.append({"path": self.path, "authorization": self.headers["Authorization"], **message["params"]["arguments"]})
            text, failed = Machine.script.pop(0)
            self.send_response(200)
            self.end_headers()
            for event in (
                {"method": "notifications/progress", "params": {"message": "[3s] Read a.txt"}},
                {"id": message["id"], "result": {"content": [{"type": "text", "text": text}], "isError": failed}},
            ):
                self.wfile.write(f": still working\n\nevent: message\ndata: {json.dumps(event)}\n\n".encode())

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Machine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Machine.url = f"http://127.0.0.1:{server.server_port}"
    try:
        yield Machine
    finally:
        server.shutdown()
        server.server_close()


def _lead(machine, name="claude"):
    entry = {"name": name, "use": "deerflow.models.native_lead:NativeLead", "model": f"{name}-model", "url": f"{machine.url}/lead/{name}", "authorization": "Bearer secret", "working_dir": "/dev"}
    config = AppConfig.model_validate({"models": [entry], "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"}})
    return create_chat_model(name, thinking_enabled=True, app_config=config, attach_tracing=False)


def _answer(text, conversation="c-1"):
    return f"[claude-reviewer: model=x, status=success, conversation_id={conversation}, quota used: 7-day 12%]\n\n{text}", False


@tool
def read_file(path: str) -> str:
    """One of DeerFlow's own tools, which a native lead does not use."""
    raise AssertionError


def test_a_lead_answers_and_remembers_its_conversation(machine):
    machine.script = [_answer("Hello."), _answer("It is blue.")]
    agent = create_agent(_lead(machine), tools=[read_file], system_prompt="DeerFlow's own rules.", checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}

    first = agent.invoke({"messages": [HumanMessage("Remember blue.")]}, thread)["messages"][-1]
    second = agent.invoke({"messages": [HumanMessage("Which color?")]}, thread)["messages"][-1]

    assert (first.text, second.text) == ("Hello.", "It is blue.")
    assert first.additional_kwargs["reasoning_content"] == "[3s] Read a.txt\n"
    assert [asked["prompt"] for asked in machine.asked] == ["Remember blue.", "Which color?"]
    assert [asked.get("conversation_id") for asked in machine.asked] == [None, "c-1"]
    assert machine.asked[0]["authorization"] == "Bearer secret"
    assert (machine.asked[0]["working_dir"], machine.asked[0]["model"]) == ("/dev", "claude-model")


def test_a_chat_can_change_hands_and_come_back(machine):
    machine.script = [_answer("I am Claude."), _answer("I am Gemini.", "g-1"), _answer("Back again.")]
    messages = [SystemMessage("Rules."), HumanMessage("One."), AIMessage("From GPT.", response_metadata={"model_name": "gpt-x"}), HumanMessage("hidden", additional_kwargs={"hide_from_ui": True}), HumanMessage("Two.")]
    for name, then in (("claude", "Three."), ("gemini", "Four."), ("claude", None)):
        messages += [_lead(machine, name).invoke(messages), *([HumanMessage(then)] if then else [])]

    new, other, back = machine.asked
    assert new["prompt"] == "<conversation_so_far>\nThe user:\nOne.\n\nAnother model (gpt-x):\nFrom GPT.\n</conversation_so_far>\n\nThe user now writes:\n\nTwo."
    assert "conversation_id" not in other and "Another model (claude-model):\nI am Claude." in other["prompt"] and other["prompt"].endswith("Three.")
    assert back["conversation_id"] == "c-1"
    assert "I am Gemini." in back["prompt"] and "One." not in back["prompt"] and back["prompt"].endswith("Four.")


def test_long_work_goes_on_after_the_time_limit_of_one_call(machine):
    machine.script = [("[claude-reviewer: status=timeout, conversation_id=c-9]\n\nClaude did not finish within 1140s. Call peer_review again", True), _answer("Done.", "c-9")]

    answer = _lead(machine).invoke("Build it.")

    assert answer.text == "Done."
    assert [(asked["prompt"], asked.get("conversation_id")) for asked in machine.asked] == [("Build it.", None), ("Go on where you were interrupted.", "c-9")]


def test_a_failure_is_shown_once_and_not_repeated(machine):
    machine.script = [("[claude-reviewer: status=no-result, conversation_id=]\n\nError: usage limit reached", True)]

    answer = _lead(machine).invoke("Hello.")

    assert "usage limit reached" in answer.text
    assert "native_lead" not in answer.response_metadata
    assert len(machine.asked) == 1
