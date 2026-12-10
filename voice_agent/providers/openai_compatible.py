"""Text agent for any OpenAI-compatible Chat Completions endpoint.

Works unchanged with OpenAI, Gemini (``.../v1beta/openai/``), Groq, OpenRouter, Mistral,
Together, or a local Ollama / vLLM / llama.cpp server - only ``base_url``, ``model`` and
the key change. It uses exactly the same system instruction, tools and retriever as the
realtime adapters, so it is the easiest way to develop and inspect the RAG behaviour
before connecting a microphone.

The tool loop: send messages -> if the model returns ``tool_calls``, execute each with the
``ToolRouter``, append a ``tool`` message per call, and ask again; stop when the model
answers with text (or after ``max_rounds``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

import requests

from ..tools import LOOK_PENDING, ToolRouter, ToolSpec
from .base import ProviderConfig


def to_chat_tools(specs: list[ToolSpec]) -> list[dict]:
    return [{"type": "function", "function": {"name": s.name, "description": s.description,
                                               "parameters": s.parameters}} for s in specs]


@dataclass
class TextAgent:
    cfg: ProviderConfig
    system_instruction: str
    router: ToolRouter
    specs: list[ToolSpec]
    max_rounds: int = 4
    trace: bool = False
    history: list[dict] = field(default_factory=list)

    def _chat(self, messages: list[dict]) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        body = {"model": self.cfg.model, "messages": messages, "tools": to_chat_tools(self.specs),
                "tool_choice": "auto", "temperature": 0.3}
        r = requests.post(f"{self.cfg.base_url.rstrip('/')}/chat/completions", headers=headers,
                          json=body, timeout=120)
        if r.status_code >= 400:
            raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
        return r.json()["choices"][0]["message"]

    async def ask(self, question: str) -> str:
        messages = [{"role": "system", "content": self.system_instruction}, *self.history,
                    {"role": "user", "content": question}]
        for _ in range(self.max_rounds):
            msg = self._chat(messages)
            calls = msg.get("tool_calls") or []
            if not calls:
                answer = (msg.get("content") or "").strip()
                self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
                return answer
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for call in calls:
                fn = call["function"]
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                if self.trace:
                    print(f"[tool] {fn['name']}({json.dumps(args, ensure_ascii=False)})")
                result = await self.router.handle(fn["name"], args)
                if result == LOOK_PENDING:
                    result = "Vision is not available in text mode."
                if self.trace and fn["name"] == "search_knowledge":
                    print(f"[tool] -> {len(result)} chars returned to the model")
                messages.append({"role": "tool", "tool_call_id": call.get("id", fn["name"]), "content": result})
        return "Sorry, I could not complete that."

    def reset(self) -> None:
        """New visitor: the conversation history is dropped, the system instruction stays."""
        self.history.clear()

    @property
    def last_exchange(self) -> Optional[tuple[str, str]]:
        return (self.history[-2]["content"], self.history[-1]["content"]) if len(self.history) >= 2 else None
