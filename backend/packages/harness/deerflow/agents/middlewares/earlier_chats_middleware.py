"""Shows a lead what the user's earlier chats hold about a new message, before the lead starts.

A small server on the user's machine searches the user's chats with every agent and answers with a few passages, or with nothing.
A find goes into the chat as a finished tool step: the user sees which chats came up, and the lead reads them as something that was
looked up, not as something the user said. Without a find, or when the server does not answer in time, the chat goes on as usual.

Enable it for the lead under ``extensions.middlewares`` in ``config.yaml``, with the server's address and Authorization header.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from typing import Any, override

import httpx
from deerflow_extension_api import ContentKind, provenance_kwargs
from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.config import get_config
from langgraph.runtime import Runtime
from pydantic import BaseModel

from deerflow.agents.middlewares.input_sanitization_middleware import neutralize_untrusted_tags

logger = logging.getLogger(__name__)

TOOL_NAME = "earlier_chats"


class Find(BaseModel):
    chats: list[str] = []
    title: str = ""
    text: str = ""


def _is_from_the_user(message: BaseMessage) -> bool:
    return isinstance(message, HumanMessage) and not message.additional_kwargs.get("hide_from_ui")


class EarlierChatsMiddleware(AgentMiddleware[AgentState]):
    def __init__(self, url: str, authorization_env: str, timeout_seconds: float = 15) -> None:
        super().__init__()
        self._url = url
        self._authorization = os.environ[authorization_env]
        self._timeout = timeout_seconds

    async def _look_up(self, request: dict[str, Any]) -> Find:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(self._url, json=request, headers={"Authorization": self._authorization})
            response.raise_for_status()
            return Find.model_validate_json(response.content)

    @override
    async def abefore_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        messages = state["messages"]
        if not messages or not _is_from_the_user(messages[-1]) or not messages[-1].text.strip():
            return None
        request = {
            "message": messages[-1].text,
            # Both shrink when the chat is summarized. A subject may come up again then, because the lead no longer has its passages.
            "said_before": [message.text for message in messages[:-1] if _is_from_the_user(message)],
            "already_shown": [chat for message in messages if isinstance(message, ToolMessage) and message.name == TOOL_NAME for chat in message.artifact or []],
            "chat": get_config().get("configurable", {}).get("thread_id"),
        }
        try:
            async with asyncio.timeout(self._timeout):
                found = await self._look_up(request)
        except (httpx.HTTPError, TimeoutError, ValueError) as error:
            logger.warning("Earlier chats were not searched: %s", type(error).__name__)
            return None
        if not found.chats:
            return None
        stamp = provenance_kwargs(ContentKind.MIDDLEWARE_INJECTION, TOOL_NAME)
        call = {"name": TOOL_NAME, "args": {"description": found.title}, "id": f"call_{uuid.uuid4().hex}", "type": "tool_call"}
        return {
            "messages": [
                AIMessage(content="", tool_calls=[call], additional_kwargs=stamp),
                ToolMessage(content=neutralize_untrusted_tags(found.text), name=TOOL_NAME, tool_call_id=call["id"], artifact=found.chats, additional_kwargs=stamp),
            ]
        }

    @override
    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """For the embedded client, which runs the graph without an event loop."""
        return asyncio.run(self.abefore_agent(state, runtime))
