"""Pinned-fact extraction: an offline, human-in-the-loop path from documents to the prompt.

When a document is added, a text model proposes the few facts that deserve to live
in the system instruction permanently (structured JSON output with a quote of the
source sentence). A person approves them; then ``merge_facts`` publishes new topics
directly and holds back any fact that contradicts an already published value.

Everything else in the document stays retrievable through RAG only.
"""

from __future__ import annotations

import json

from .context import Fact

INSTRUCTION = (
    "Read the document below and extract ONLY the essential facts a venue host must keep in "
    "memory at all times, whatever the conversation is about. Every fact you propose will be "
    "included in every future conversation, so be very selective: this is NOT a summary.\n"
    "Prioritise opening hours and locations, non-negotiable safety rules, and data that must be "
    "quoted instantly. Skip secondary details that can be looked up on demand.\n"
    "Return at most 5-8 facts as JSON: {\"facts\": [{\"topic\": snake_case key, \"value\": one short "
    "sentence, \"quote\": exact source sentence}]}. Do not invent anything. An empty list is better "
    "than a padded one."
)


def propose_facts(text: str, cfg=None) -> list[dict]:
    """Candidate facts for human review, from any OpenAI-compatible endpoint (JSON mode).

    Failures return [] so a document upload never blocks on this step.
    """
    import requests

    from .providers.base import ProviderConfig

    cfg = cfg or ProviderConfig.from_env(provider="openai-compatible")
    if not text.strip():
        return []
    try:
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        r = requests.post(f"{cfg.base_url.rstrip('/')}/chat/completions", headers=headers, timeout=120, json={
            "model": cfg.model, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": text}]})
        r.raise_for_status()
        facts = json.loads(r.json()["choices"][0]["message"]["content"]).get("facts", [])
        return [f for f in facts if f.get("topic") and f.get("value")]
    except Exception as exc:
        print(f"[facts] extraction failed: {exc}")
        return []


def merge_facts(new: list[Fact], existing: list[Fact]) -> tuple[list[Fact], list[Fact]]:
    """Split approved candidates into (publish, conflicts) by exact topic key."""
    by_topic = {f.topic: f for f in existing}
    publish, conflicts = [], []
    for fact in new:
        current = by_topic.get(fact.topic)
        if current is None:
            publish.append(fact)
        elif current.value != fact.value:
            conflicts.append(fact)
    return publish, conflicts
