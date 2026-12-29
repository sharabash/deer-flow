"""Lets the official Claude or Antigravity program lead a chat, signed in with the user's own plan.

The program is the whole agent: it has its own tools, reads and writes the user's files and remembers the conversation. DeerFlow
passes it what the user wrote and shows its answer, so this model never asks for one of DeerFlow's tools. A small server on the
user's machine starts the program and speaks MCP over HTTP; this file knows only that server's address.

The program's conversation id travels in the answer's ``response_metadata``. The chat itself is therefore the only record: a lead
that comes back after another model answered gets what it missed, and a new lead gets the conversation so far.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field, SecretStr

_METADATA_KEY = "native_lead"
# The server ends one call after 19 minutes. A lead that is still at work goes on in the next call, for about four hours.
_CALL_SECONDS = 1140
_MAX_CALLS = 13
_MAX_HISTORY_CHARS = 60_000
_HEADER = re.compile(r"\A\[[\w-]+: (?P<facts>[^\n]*)\]\s*")
_CONVERSATION = re.compile(r"conversation_id=([\w-]+)")


def _is_shown(message: BaseMessage) -> bool:
    return isinstance(message, HumanMessage | AIMessage) and not message.additional_kwargs.get("hide_from_ui") and bool(message.text.strip())


def _speaker(message: BaseMessage) -> str:
    return "The user" if isinstance(message, HumanMessage) else f"Another model ({message.response_metadata.get('model_name') or 'unknown'})"


class NativeLead(BaseChatModel):
    model: str
    url: str = Field(description="Address of the program's lead endpoint on the user's machine.")
    authorization: SecretStr = Field(description="Value of the Authorization header, such as ``Bearer ...``.")
    working_dir: str = Field(description="Folder on the user's machine in which the program starts.")

    @property
    def _llm_type(self) -> str:
        return "native-lead"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> NativeLead:
        """The program brings its own tools."""
        return self

    def _next_message(self, messages: list[BaseMessage]) -> tuple[str, str | None]:
        """What the program has not seen yet, and the id of its conversation."""
        conversation, seen = None, 0
        for index, message in enumerate(messages):
            known = message.response_metadata.get(_METADATA_KEY) if isinstance(message, AIMessage) else None
            if known and known["url"] == self.url:
                conversation, seen = known["conversation_id"], index + 1
        new = [message for message in messages[seen:] if _is_shown(message)]
        if not new:
            raise ValueError("There is no message to answer.")
        *earlier, last = new
        # DeerFlow runs no tools for this lead. What follows the user's message was looked up for the lead before it starts.
        looked_up = [message.text for message in messages[messages.index(last) + 1 :] if isinstance(message, ToolMessage)]
        prompt = "\n\n".join([last.text, *looked_up])
        if not earlier:
            return prompt, conversation
        history = "\n\n".join(f"{_speaker(message)}:\n{message.text}" for message in earlier)
        if len(history) > _MAX_HISTORY_CHARS:
            history = "[The beginning is left out.]\n" + history[-_MAX_HISTORY_CHARS:]
        return f"<conversation_so_far>\n{history}\n</conversation_so_far>\n\nThe user now writes:\n\n{prompt}", conversation

    async def _call(self, client: httpx.AsyncClient, prompt: str, conversation: str | None) -> AsyncIterator[dict[str, Any]]:
        """Yields the server's messages for one call: signs of progress, then the result."""
        arguments = {"prompt": prompt, "working_dir": self.working_dir, "model": self.model, "timeout_sec": _CALL_SECONDS}
        if conversation:
            arguments["conversation_id"] = conversation
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "delegate", "arguments": arguments, "_meta": {"progressToken": 1}}}
        async with client.stream("POST", self.url, json=request, headers={"Authorization": self.authorization.get_secret_value()}) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    yield json.loads(line[6:])

    async def _astream(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager: AsyncCallbackManagerForLLMRun | None = None, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        prompt, conversation = self._next_message(messages)
        async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10)) as client:  # The server sends a sign of life every second.
            for _ in range(_MAX_CALLS):
                text, failed = "", True
                async for message in self._call(client, prompt, conversation):
                    if message.get("method") == "notifications/progress":
                        note = message["params"].get("message", "")
                        chunk = ChatGenerationChunk(message=AIMessageChunk(content="", additional_kwargs={"reasoning_content": f"{note}\n"}))
                        if run_manager:
                            await run_manager.on_llm_new_token("", chunk=chunk)
                        yield chunk
                    elif "error" in message:
                        text = message["error"]["message"]
                    elif "result" in message:
                        text, failed = message["result"]["content"][0]["text"], bool(message["result"].get("isError"))
                header = _HEADER.match(text)
                facts = header["facts"] if header else ""
                if found := _CONVERSATION.search(facts):
                    conversation = found[1]
                if failed and found and "did not finish within" in text:
                    prompt = "Go on where you were interrupted."
                    continue
                break
        # An error is an answer too. Raising it would make DeerFlow start the whole task again.
        answer = text[header.end() :] if header else text
        metadata = {_METADATA_KEY: {"url": self.url, "conversation_id": conversation, "run": facts}} if conversation else {}
        chunk = ChatGenerationChunk(message=AIMessageChunk(content=answer or "The program ended without an answer.", response_metadata={"model_name": self.model, **metadata}))
        if run_manager:
            await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
        yield chunk

    async def _agenerate(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager: AsyncCallbackManagerForLLMRun | None = None, **kwargs: Any) -> ChatResult:
        whole = None
        async for chunk in self._astream(messages, stop, run_manager, **kwargs):
            whole = chunk if whole is None else whole + chunk
        message = whole.message
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=message.content, additional_kwargs=message.additional_kwargs, response_metadata=message.response_metadata))])

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any) -> ChatResult:
        return asyncio.run(self._agenerate(messages, stop, **kwargs))
