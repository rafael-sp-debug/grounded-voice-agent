"""What every LLM provider adapter shares.

The rest of the system - context assembly, retrieval, tools, robot outputs - is
provider-independent. An adapter only has to:

1. translate ``ToolSpec`` into the provider's tool format,
2. open a session with the system instruction and tools,
3. stream microphone audio up and speaker audio down,
4. turn the provider's tool calls into ``ToolRouter.handle(name, args)`` and send the result back,
5. report barge-in (``on_interrupted``) and turn boundaries.

Two families exist:

* **Realtime (speech-to-speech)** - ``gemini-live``, ``openai-realtime``. One WebSocket
  carries audio both ways; voice activity detection and turn taking happen server-side.
* **Text** - ``openai-compatible``: any Chat Completions endpoint (OpenAI, Gemini's
  OpenAI-compatible endpoint, Groq, OpenRouter, Mistral, a local Ollama / vLLM ...). Used
  for the text console, for tests and for cascaded STT -> LLM -> TTS deployments.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Optional

from ..robot.interface import HumanoidInterface
from ..tools import ToolRouter

KEY_FALLBACKS = {
    "gemini-live": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "openai-realtime": ("OPENAI_API_KEY",),
    "openai-compatible": ("OPENAI_API_KEY", "GOOGLE_API_KEY"),
}
DEFAULT_MODELS = {
    "gemini-live": "gemini-3.8-live",
    "openai-realtime": "gpt-realtime",
    "openai-compatible": "gemini-2.5-flash",
}
DEFAULT_BASE_URLS = {
    # Gemini exposes an OpenAI-compatible endpoint, so the same key works in text mode.
    "openai-compatible": "https://generativelanguage.googleapis.com/v1beta/openai/",
}


@dataclass
class ProviderConfig:
    provider: str = "gemini-live"
    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    voice: Optional[str] = None
    silence_ms: int = 600           # end-of-turn silence for server VAD (500-800 ms works well)
    inactivity_s: int = 45          # blank session for the next visitor after this much silence
    enable_web_search: bool = False

    @classmethod
    def from_env(cls, **overrides) -> "ProviderConfig":
        provider = overrides.pop("provider", None) or os.environ.get("VOICE_AGENT_PROVIDER", "gemini-live")
        key = os.environ.get("VOICE_AGENT_API_KEY") or next(
            (os.environ[k] for k in KEY_FALLBACKS.get(provider, ()) if os.environ.get(k)), None)
        cfg = cls(provider=provider, api_key=key,
                  model=os.environ.get("VOICE_AGENT_MODEL") or DEFAULT_MODELS.get(provider),
                  base_url=os.environ.get("VOICE_AGENT_BASE_URL") or DEFAULT_BASE_URLS.get(provider))
        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg


class Reconnect(Exception):
    """Transient loss of the session: reconnect, resuming the conversation if the provider can."""


class RealtimeSession:
    """Shared lifecycle of a speech-to-speech session.

    Subclasses implement ``converse(resume)``: open one connection and run it until it
    ends (raise ``Reconnect`` on a transient drop). This class owns the audio queues, the
    per-visitor inactivity reset and the reconnect back-off.
    """

    input_rate = 16_000     # microphone PCM16 sample rate the provider expects
    output_rate = 24_000    # PCM16 sample rate of the audio it returns
    max_consecutive_reconnects = 5

    def __init__(self, cfg: ProviderConfig, system_instruction: str, router: ToolRouter,
                 robot: HumanoidInterface, tools):
        if not cfg.api_key:
            raise SystemExit(f"No API key for provider '{cfg.provider}'. Set VOICE_AGENT_API_KEY (see .env.example).")
        self.cfg, self.system_instruction, self.router, self.robot, self.tools = cfg, system_instruction, router, robot, tools
        self.mic: asyncio.Queue = asyncio.Queue(maxsize=10)
        self.speaker: asyncio.Queue = asyncio.Queue()
        self.last_activity, self.had_activity = time.time(), False
        self.speaking = False
        self._tasks: set[asyncio.Task] = set()

    # -- hooks used by subclasses ------------------------------------------------
    def touch(self) -> None:
        self.last_activity, self.had_activity = time.time(), True

    def play(self, pcm: bytes) -> None:
        if not self.speaking:
            self.speaking = True
            self.robot.set_speaking(True)
        self.speaker.put_nowait(pcm)

    def turn_done(self) -> None:
        if self.speaking:
            self.speaking = False
            self.robot.set_speaking(False)

    def on_interrupted(self) -> None:
        """Barge-in: the visitor spoke over the answer. Go quiet *and* still."""
        self.flush_speaker()
        self.robot.stop_motion()
        self.turn_done()

    def flush_speaker(self) -> None:
        while not self.speaker.empty():
            self.speaker.get_nowait()

    def spawn(self, coro) -> None:
        """Tool calls run as tasks: a slow retrieval must never block the receive loop."""
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def watch_inactivity(self) -> None:
        while True:
            await asyncio.sleep(1)
            if self.had_activity and time.time() - self.last_activity > self.cfg.inactivity_s:
                return

    # -- to implement -----------------------------------------------------------
    async def converse(self, resume: bool) -> None:
        raise NotImplementedError

    @property
    def can_resume(self) -> bool:
        return False

    # -- lifecycle ---------------------------------------------------------------
    async def run(self, mic_task, speaker_task) -> None:
        io = [asyncio.create_task(mic_task(self.mic)), asyncio.create_task(speaker_task(self.speaker))]
        resume, failures = False, 0
        try:
            while True:
                if not resume:
                    self.had_activity, self.last_activity = False, time.time()
                    self.flush_speaker()  # never play the tail of an answer meant for someone else
                started = time.monotonic()
                try:
                    await self.converse(resume)
                    resume, failures = False, 0        # inactivity: next visitor, blank context
                    print("[session] idle - new conversation for the next visitor")
                    continue
                except Reconnect:
                    pass
                failures = 0 if time.monotonic() - started > 30 else failures
                failures += 1
                if failures > self.max_consecutive_reconnects:
                    raise RuntimeError("Lost the connection too many times in a row.")
                resume = self.can_resume
                await asyncio.sleep(min(2 ** (failures - 1), 8))
        finally:
            for t in [*io, *self._tasks]:
                t.cancel()
            self.robot.stop_motion()
