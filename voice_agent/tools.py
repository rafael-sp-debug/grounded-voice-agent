"""Provider-neutral tool definitions and their dispatcher.

Tools are declared once, as plain JSON Schema, and every provider adapter translates
them to its own wire format (Gemini ``FunctionDeclaration``, OpenAI ``function`` tools,
...). The router that executes them does not know which model asked.

Blocking vs non-blocking
------------------------
* **Blocking** - the model must wait for the result before speaking. Used for
  ``search_knowledge``: otherwise a real-time model starts answering before retrieval
  returns and fills the gap with invented data. Also ``log_unanswered`` and ``look``.
* **Non-blocking** - body actions run while the model keeps talking, so a wave never
  adds latency to the spoken answer.

Providers that support the distinction natively (Gemini Live ``behavior``) receive it;
for the others the router simply answers body actions instantly, which has the same
effect.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path

from .retrieval import HybridRetriever
from .robot.interface import GESTURES, HumanoidInterface

LOOK_PENDING = "__CAPTURE_PENDING__"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict          # JSON Schema of the arguments
    blocking: bool


_NO_ARGS = {"type": "object", "properties": {}}

TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec("search_knowledge", "Search the venue's documents for specific information. Use it before "
             "answering any factual question that is not in PINNED FACTS.",
             {"type": "object", "properties": {"query": {"type": "string", "description":
              "A short, self-contained search query (resolve 'it'/'that' to the actual subject)."}},
              "required": ["query"]}, blocking=True),
    ToolSpec("log_unanswered", "Record a visitor question you could not answer from the documents or pinned facts.",
             {"type": "object", "properties": {"question": {"type": "string", "description":
              "Short, with no names or personal data"}}, "required": ["question"]}, blocking=True),
    ToolSpec("greet", "Wave hello with the arm.", _NO_ARGS, blocking=False),
    ToolSpec("express", "Perform an arm gesture. Options: " + ", ".join(g for g in GESTURES if g != "greet") + ".",
             {"type": "object", "properties": {"gesture": {"type": "string",
              "enum": [g for g in GESTURES if g != "greet"]}}, "required": ["gesture"]}, blocking=False),
    ToolSpec("crouch", "Lower the body to talk with children.", _NO_ARGS, blocking=False),
    ToolSpec("stand_up", "Stand up from a crouch.", _NO_ARGS, blocking=False),
    ToolSpec("photo_mode", "Stay still with relaxed arms so people can pose for a photo.", _NO_ARGS, blocking=False),
    ToolSpec("look", "Take a high-quality picture with the head camera.", _NO_ARGS, blocking=True),
)

BODY_TOOLS = {"greet", "express", "crouch", "stand_up", "photo_mode", "look"}


def specs(body: bool = True) -> list[ToolSpec]:
    """All tools, or only the knowledge tools for a text-only deployment."""
    return [t for t in TOOL_SPECS if body or t.name not in BODY_TOOLS]


class ToolRouter:
    def __init__(self, retriever: HybridRetriever, robot: HumanoidInterface, n_results: int = 8,
                 max_chars: int = 6000, log_path: Path = Path("runtime/events.jsonl"), trace: bool = False):
        self.retriever, self.robot = retriever, robot
        self.n_results, self.max_chars = n_results, max_chars
        self.log_path, self.trace = log_path, trace

    def _log(self, kind: str, **data) -> None:
        """Event log for post-event reports: which searches ran, what found nothing."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "kind": kind, **data}, ensure_ascii=False) + "\n")

    def _search(self, query: str) -> str:
        results = self.retriever.search(query, self.n_results)
        if self.trace:
            print(f"\n[rag] query: {query!r}")
            for i, r in enumerate(results, 1):
                print(f"[rag]   {i}. {r.method:<10} score={r.score:.4f}  {r.chunk.source} :: {r.chunk.title}")
        if not results:
            return "No relevant information was found in the knowledge base."
        return "\n\n".join(r.chunk.text for r in results)[: self.max_chars]

    async def handle(self, name: str, args: dict) -> str:
        if name == "search_knowledge":
            query = args.get("query", "")
            # Retrieval is synchronous and CPU-bound: run it off the event loop so the
            # microphone and speaker tasks never stall while it searches.
            text = await asyncio.to_thread(self._search, query)
            self._log("search", query=query, chars=len(text))
            return text
        if name == "log_unanswered":
            self._log("unanswered", question=args.get("question", ""))
            return "Logged. Tell the visitor briefly that a member of staff can help with that."
        if name == "greet":
            return self.robot.gesture("greet")
        if name == "express":
            return self.robot.gesture(args.get("gesture", "think"))
        if name == "crouch":
            return self.robot.set_posture("crouch")
        if name == "stand_up":
            return self.robot.set_posture("stand")
        if name == "photo_mode":
            return self.robot.hold_still()
        if name == "look":
            return LOOK_PENDING
        return f"Unknown tool '{name}'."
