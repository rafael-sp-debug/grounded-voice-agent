"""System-instruction assembly: what goes into the model's context, and what does not.

The context is layered, from most stable to most specific:

1. **Persona** - who the assistant is and how it speaks (editable text, may contain
   ``{placeholders}`` filled from the deployment profile).
2. **Embodiment** - what the robot body can and cannot do, so the model never
   promises an action it has no tool for.
3. **Pinned facts** - a short list of human-approved facts that must be available in
   every turn without a tool call (opening hours, location, safety rules).
4. **Tool protocol** - fixed rules on *when* to call each tool. Without it a model
   with tools available still answers from general knowledge by default.

Full documents are deliberately **not** in the prompt: they are retrieved on demand
through the ``search_knowledge`` tool. This keeps the per-turn token cost flat no
matter how large the knowledge base grows, and keeps the audio session's context
window for the conversation itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

DEFAULT_PERSONA = (
    "You are {assistant}, a friendly guide at {venue}. You speak in short, natural "
    "sentences suited to a spoken conversation, and you can be interrupted at any time."
)

EMBODIMENT = (
    "YOUR BODY: you are a humanoid robot. You speak through a speaker and move your arms: "
    "you can greet, shake hands and express a few emotions with the gesture tools. You cannot "
    "walk on voice command and you cannot carry objects. When someone asks for a gesture you "
    "have, perform it with the tool and confirm it in a few words."
)

TOOL_PROTOCOL = (
    "TOOL PROTOCOL (always follow it):\n"
    "- On a greeting, call 'greet' immediately, before answering with words.\n"
    "- If you are asked something specific that is not in PINNED FACTS, call "
    "'search_knowledge' before answering. Do not answer from general knowledge when the "
    "topic may be documented.\n"
    "- If 'search_knowledge' returns several items with very similar names and the question "
    "does not say which one, ASK which one before answering. Never mix their data.\n"
    "- If you still cannot answer after searching, call 'log_unanswered' with the question "
    "summarised and without personal data, and say a member of staff can help.\n"
    "- SPEECH FORMAT: everything you write is spoken aloud. Use short plain sentences; no markdown, "
    "lists, emoji or URLs.\n"
    "- LANGUAGE: answer in {language}."
)


@dataclass
class Fact:
    topic: str
    value: str
    source: str = "manual"
    active: bool = True


@dataclass
class Profile:
    persona: str = DEFAULT_PERSONA
    fields: dict = field(default_factory=lambda: {"assistant": "Nova", "venue": "the exhibition"})
    facts: list[Fact] = field(default_factory=list)
    language: str = "the visitor's language"
    extra_rules: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "Profile":
        data = json.loads(path.read_text(encoding="utf-8"))
        facts = [Fact(**f) for f in data.pop("facts", [])]
        return cls(facts=facts, **data)


class _Defaults(dict):
    def __missing__(self, key):  # unknown placeholders stay visible instead of crashing
        return "{" + key + "}"


def build_system_instruction(profile: Profile, redact: Optional[Callable[[str], str]] = None) -> str:
    parts = [profile.persona.format_map(_Defaults(profile.fields)), EMBODIMENT]
    facts = [f for f in profile.facts if f.active]  # inactive facts stay stored but are not sent
    if facts:
        lines = [f"- {f.topic}: {redact(f.value) if redact else f.value} (source: {f.source})" for f in facts]
        parts.append("PINNED FACTS (use these exact values, never contradict them):\n" + "\n".join(lines))
    rules = TOOL_PROTOCOL.format(language=profile.language)
    if profile.extra_rules:
        rules += "\n" + "\n".join(f"- {r}" for r in profile.extra_rules)
    parts.append(rules)
    return "\n\n".join(parts)
