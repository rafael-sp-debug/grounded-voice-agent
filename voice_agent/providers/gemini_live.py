"""Gemini Live API adapter (native-audio model over WebSocket, ``google-genai`` SDK).

Provider-specific features used:

* ``behavior`` BLOCKING / NON_BLOCKING on each function, and ``WHEN_IDLE`` scheduling
  for non-blocking results (``SILENT`` ends the turn mute when the model answers a
  greeting only with the gesture call).
* ``session_resumption`` handles: a ``GoAway`` or transient close code reconnects
  without losing the conversation.
* ``context_window_compression`` (sliding window): removes the session length limit.
* Input/output transcription: the only way to audit why a tool was or was not called.
"""

from __future__ import annotations

import asyncio
from typing import Optional

from google import genai
from google.genai import errors, types

from ..tools import LOOK_PENDING, ToolSpec
from .base import ProviderConfig, Reconnect, RealtimeSession

TRANSIENT_CLOSE_CODES = {1000, 1001, 1006, 1011, 1012, 1013, 1014}  # not 1007/1008: config errors


def _schema(js: dict) -> types.Schema:
    kind = js.get("type", "object").upper()
    if kind == "OBJECT":
        return types.Schema(type="OBJECT", required=js.get("required", []),
                            properties={k: _schema(v) for k, v in js.get("properties", {}).items()})
    return types.Schema(type=kind, description=js.get("description"), enum=js.get("enum"))


def to_gemini_tools(specs: list[ToolSpec], web_search: bool = False) -> list[types.Tool]:
    fns = [types.FunctionDeclaration(
        name=s.name, description=s.description, parameters=_schema(s.parameters),
        behavior=types.Behavior.BLOCKING if s.blocking else types.Behavior.NON_BLOCKING) for s in specs]
    tools = [types.Tool(function_declarations=fns)]
    if web_search:
        tools.append(types.Tool(google_search=types.GoogleSearch()))
    return tools


class GeminiLiveSession(RealtimeSession):
    input_rate, output_rate = 16_000, 24_000

    def __init__(self, cfg: ProviderConfig, system_instruction, router, robot, specs: list[ToolSpec]):
        super().__init__(cfg, system_instruction, router, robot, to_gemini_tools(specs, cfg.enable_web_search))
        self.blocking = {s.name for s in specs if s.blocking}
        self.client = genai.Client(api_key=cfg.api_key, http_options={"api_version": "v1alpha"})
        self.resume_handle: Optional[str] = None

    @property
    def can_resume(self) -> bool:
        return bool(self.resume_handle)

    def config(self, resume: bool) -> dict:
        return {
            "response_modalities": ["AUDIO"],
            "system_instruction": self.system_instruction,
            "tools": self.tools,
            "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": self.cfg.voice or "Puck"}}},
            "input_audio_transcription": {},
            "output_audio_transcription": {},
            "realtime_input_config": {"automatic_activity_detection": {"silence_duration_ms": self.cfg.silence_ms}},
            "context_window_compression": {"sliding_window": {}},
            "session_resumption": {"handle": self.resume_handle} if resume and self.resume_handle else {},
        }

    async def converse(self, resume: bool) -> None:
        if not resume:
            self.resume_handle = None
        async with self.client.aio.live.connect(model=self.cfg.model, config=self.config(resume)) as session:
            print("[gemini] resumed" if resume else "[gemini] new conversation")
            tasks = [asyncio.create_task(self._uplink(session)), asyncio.create_task(self._downlink(session)),
                     asyncio.create_task(self.watch_inactivity())]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for t in done:
                if not t.cancelled() and t.exception():
                    raise t.exception()

    async def _uplink(self, session) -> None:
        while True:
            chunk = await self.mic.get()
            await session.send_realtime_input(audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={self.input_rate}"))

    async def _tool(self, session, call) -> None:
        try:
            result = await self.router.handle(call.name, dict(call.args or {}))
            if result == LOOK_PENDING:
                jpeg = self.robot.capture_image()
                if jpeg:
                    await session.send_realtime_input(video=types.Blob(data=jpeg, mime_type="image/jpeg"))
                result = "Image captured. Describe what you see." if jpeg else "The camera is not available."
            scheduling = None if call.name in self.blocking else types.FunctionResponseScheduling.WHEN_IDLE
            await session.send_tool_response(function_responses=[types.FunctionResponse(
                id=call.id, name=call.name, response={"result": result}, scheduling=scheduling)])
        except Exception as exc:
            print(f"[tool] {call.name} failed: {exc}")

    async def _downlink(self, session) -> None:
        heard, said = [], []
        try:
            async for msg in session.receive():
                self.touch()
                upd = msg.session_resumption_update
                if upd and upd.resumable and upd.new_handle:
                    self.resume_handle = upd.new_handle
                if msg.go_away:
                    raise Reconnect()
                sc = msg.server_content
                if sc:
                    if sc.input_transcription and sc.input_transcription.text:
                        heard.append(sc.input_transcription.text)
                    if sc.output_transcription and sc.output_transcription.text:
                        said.append(sc.output_transcription.text)
                    for part in (sc.model_turn.parts if sc.model_turn else []):
                        if part.inline_data and part.inline_data.data:
                            self.play(part.inline_data.data)
                    if sc.interrupted:
                        self.on_interrupted()
                    if sc.turn_complete or sc.interrupted:
                        if heard:
                            print(f"[user]  {''.join(heard)}")
                        if said:
                            print(f"[agent] {''.join(said)}{' (cut)' if sc.interrupted else ''}")
                        heard, said = [], []
                    if sc.turn_complete:
                        self.turn_done()
                if msg.tool_call:
                    for call in msg.tool_call.function_calls:
                        print(f"[tool]  {call.name}({dict(call.args or {})})")
                        self.spawn(self._tool(session, call))
        except errors.APIError as exc:
            if exc.code in TRANSIENT_CLOSE_CODES:
                raise Reconnect() from exc
            raise
