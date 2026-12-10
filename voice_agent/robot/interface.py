"""The only contract between the voice agent and a robot body.

The agent never talks to motors. It emits a small set of high-level outputs and the
robot side decides how to execute them safely (trajectory generation, joint limits,
arbitration with a remote controller, emergency stop). Any humanoid - or a
simulator, or a plain logger - can be plugged in by implementing this class.

Outputs the agent produces
--------------------------
=====================  ==========================================================
``play_audio(pcm)``    24 kHz mono PCM16 chunks of the assistant's voice.
``stop_audio()``       Flush the speaker immediately (user barge-in).
``set_speaking(bool)`` Start/stop "talking" body language (beat gestures, LEDs).
``gesture(name)``      One-shot expressive gesture from a fixed vocabulary.
``set_posture(name)``  Whole-body posture change, e.g. ``"crouch"`` / ``"stand"``.
``hold_still()``       Freeze and relax the arms (photo mode); only an operator resumes.
``stop_motion()``      Abort the current gesture and return to the idle pose.
``capture_image()``    JPEG bytes from the head camera, for on-demand vision.
=====================  ==========================================================

Inputs the agent consumes are only the microphone stream (16 kHz mono PCM16) and,
optionally, camera frames.
"""

from __future__ import annotations

import abc
from typing import Optional

GESTURES = ("greet", "handshake", "thanks", "invite", "point", "high_five", "think", "farewell")
POSTURES = ("stand", "crouch")


class HumanoidInterface(abc.ABC):
    """Implement this for your robot. Every method must return quickly (non-blocking)."""

    @abc.abstractmethod
    def gesture(self, name: str) -> str:
        """Queue a gesture from GESTURES. Return a short status the model can read."""

    @abc.abstractmethod
    def set_speaking(self, speaking: bool) -> None: ...

    @abc.abstractmethod
    def stop_motion(self) -> None: ...

    def set_posture(self, name: str) -> str:
        return f"Posture '{name}' is not supported by this robot."

    def hold_still(self) -> str:
        return "Photo mode is not supported by this robot."

    def capture_image(self) -> Optional[bytes]:
        return None


class LoggingHumanoid(HumanoidInterface):
    """Prints every output. Use it to develop the conversation without hardware."""

    def gesture(self, name: str) -> str:
        if name not in GESTURES:
            return f"Unknown gesture '{name}'. Available: {', '.join(GESTURES)}."
        print(f"[robot] gesture -> {name}")
        return f"Performing '{name}'."

    def set_speaking(self, speaking: bool) -> None:
        print(f"[robot] speaking -> {speaking}")

    def stop_motion(self) -> None:
        print("[robot] stop motion")

    def set_posture(self, name: str) -> str:
        if name not in POSTURES:
            return f"Unknown posture '{name}'."
        print(f"[robot] posture -> {name}")
        return f"Moving to '{name}'."

    def hold_still(self) -> str:
        print("[robot] photo mode: holding still, arms relaxed")
        return "Photo mode on: I will stay still until the operator resumes me."


class HttpGestureHumanoid(LoggingHumanoid):
    """Sends outputs to a local motion service over HTTP (one process owns the motors).

    Keeping motor control in a separate real-time process means a slow LLM response,
    a garbage-collection pause or a crash in the agent can never stall the control loop.
    Expected endpoints: ``POST /gesture {"name"}``, ``POST /mode {"mode": "speaking"|"idle"}``,
    ``POST /stop``.
    """

    def __init__(self, url: str = "http://127.0.0.1:8030", timeout: float = 0.5):
        self.url, self.timeout = url.rstrip("/"), timeout

    def _post(self, path: str, payload: Optional[dict] = None) -> bool:
        import requests

        try:
            return requests.post(self.url + path, json=payload or {}, timeout=self.timeout).ok
        except requests.RequestException as exc:
            print(f"[robot] motion service unreachable: {exc}")
            return False

    def gesture(self, name: str) -> str:
        if name not in GESTURES:
            return super().gesture(name)
        return f"Performing '{name}'." if self._post("/gesture", {"name": name}) else "The arms are not available."

    def set_speaking(self, speaking: bool) -> None:
        self._post("/mode", {"mode": "speaking" if speaking else "idle"})

    def stop_motion(self) -> None:
        self._post("/stop")
