"""OpenAI Realtime API adapter (speech-to-speech over a raw WebSocket).

Mapping to the shared pipeline:

=====================================  =============================================
Realtime event                         Pipeline action
=====================================  =============================================
``session.update``                     instructions + tools + server VAD + voice
``input_audio_buffer.append``          microphone PCM16 24 kHz (base64)
``response.output_audio.delta``        speaker PCM16 24 kHz
``input_audio_buffer.speech_started``  barge-in: flush speaker, stop motion
``response.function_call_arguments.    ``ToolRouter.handle`` -> ``function_call_output``
done``
``response.done``                      if tools ran in it: ``response.create`` once
=====================================  =============================================

Differences from Gemini Live: there is no per-function blocking flag (a response that
calls a tool simply ends and waits for its output, so knowledge search is naturally
blocking), and no session-resumption handle (a dropped connection starts a new
conversation).
"""

from __future__ import annotations

import asyncio
import base64
import json

from ..tools import LOOK_PENDING, ToolSpec
from .base import ProviderConfig, Reconnect, RealtimeSession


def to_openai_tools(specs: list[ToolSpec]) -> list[dict]:
    return [{"type": "function", "name": s.name, "description": s.description, "parameters": s.parameters}
            for s in specs]


class OpenAIRealtimeSession(RealtimeSession):
    input_rate, output_rate = 24_000, 24_000
    url = "wss://api.openai.com/v1/realtime"

    def __init__(self, cfg: ProviderConfig, system_instruction, router, robot, specs: list[ToolSpec]):
        super().__init__(cfg, system_instruction, router, robot, to_openai_tools(specs))

    def session_update(self) -> dict:
        return {"type": "session.update", "session": {
            "type": "realtime",
            "instructions": self.system_instruction,
            "tools": self.tools,
            "tool_choice": "auto",
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": self.input_rate},
                          "transcription": {"model": "gpt-4o-mini-transcribe"},
                          "turn_detection": {"type": "server_vad", "silence_duration_ms": self.cfg.silence_ms,
                                             "create_response": True, "interrupt_response": True}},
                "output": {"format": {"type": "audio/pcm", "rate": self.output_rate},
                           "voice": self.cfg.voice or "marin"},
            },
        }}

    async def converse(self, resume: bool) -> None:
        import websockets

        url = f"{(self.cfg.base_url or self.url).rstrip('/')}?model={self.cfg.model}"
        headers = {"Authorization": f"Bearer {self.cfg.api_key}"}
        try:
            async with websockets.connect(url, additional_headers=headers, max_size=None) as ws:
                await ws.send(json.dumps(self.session_update()))
                print("[openai] new conversation")
                tasks = [asyncio.create_task(self._uplink(ws)), asyncio.create_task(self._downlink(ws)),
                         asyncio.create_task(self.watch_inactivity())]
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for t in done:
                    if not t.cancelled() and t.exception():
                        raise t.exception()
        except websockets.ConnectionClosedError as exc:
            raise Reconnect() from exc

    async def _uplink(self, ws) -> None:
        while True:
            chunk = await self.mic.get()
            await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()}))

    async def _run_tools(self, ws, calls: list[dict]) -> None:
        async def one(call):
            try:
                args = json.loads(call.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            result = await self.router.handle(call["name"], args)
            if result == LOOK_PENDING:
                result = "Vision is not enabled with this provider."
            return {"type": "conversation.item.create",
                    "item": {"type": "function_call_output", "call_id": call["call_id"], "output": result}}
        for item in await asyncio.gather(*(one(c) for c in calls)):
            await ws.send(json.dumps(item))
        await ws.send(json.dumps({"type": "response.create"}))

    async def _downlink(self, ws) -> None:
        calls: list[dict] = []
        async for raw in ws:
            ev = json.loads(raw)
            kind = ev.get("type", "")
            self.touch()
            if kind in ("response.output_audio.delta", "response.audio.delta"):
                self.play(base64.b64decode(ev["delta"]))
            elif kind == "input_audio_buffer.speech_started" and self.speaking:
                self.on_interrupted()
            elif kind == "conversation.item.input_audio_transcription.completed":
                print(f"[user]  {ev.get('transcript', '').strip()}")
            elif kind in ("response.output_audio_transcript.done", "response.audio_transcript.done"):
                print(f"[agent] {ev.get('transcript', '').strip()}")
            elif kind == "response.function_call_arguments.done":
                print(f"[tool]  {ev['name']}({ev.get('arguments')})")
                calls.append(ev)
            elif kind == "response.done":
                self.turn_done()
                if calls:
                    self.spawn(self._run_tools(ws, calls))
                    calls = []
            elif kind == "error":
                print(f"[openai] error: {ev.get('error')}")
