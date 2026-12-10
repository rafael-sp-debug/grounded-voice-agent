"""Local microphone and speaker with PyAudio (any USB/Bluetooth device or the robot's own, if exposed as ALSA)."""

from __future__ import annotations

import asyncio
from typing import Optional

CHUNK = 1024


def mic_task(device: Optional[int] = None, rate: int = 16_000):
    async def run(queue: asyncio.Queue) -> None:
        import pyaudio

        pa = pyaudio.PyAudio()
        stream = pa.open(format=pyaudio.paInt16, channels=1, rate=rate, input=True,
                         input_device_index=device, frames_per_buffer=CHUNK)
        try:
            while True:
                data = await asyncio.to_thread(stream.read, CHUNK, exception_on_overflow=False)
                if queue.full():
                    queue.get_nowait()  # drop the oldest chunk rather than build latency
                queue.put_nowait(data)
        finally:
            stream.close()
            pa.terminate()
    return run


def speaker_task(device: Optional[int] = None, rate: int = 24_000):
    async def run(queue: asyncio.Queue) -> None:
        import pyaudio

        pa = pyaudio.PyAudio()
        stream = pa.open(format=pyaudio.paInt16, channels=1, rate=rate, output=True,
                         output_device_index=device)
        try:
            while True:
                data = await queue.get()
                await asyncio.to_thread(stream.write, data)
        finally:
            stream.close()
            pa.terminate()
    return run
