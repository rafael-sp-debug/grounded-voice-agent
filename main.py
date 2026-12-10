"""Entry point.

    python main.py                       # voice, provider from VOICE_AGENT_PROVIDER (default gemini-live)
    python main.py --provider openai-realtime
    python main.py --text                # text console with any OpenAI-compatible endpoint
    python main.py --print-prompt        # show the assembled system instruction
"""

import argparse
import asyncio
from pathlib import Path

from voice_agent.context import Profile, build_system_instruction
from voice_agent.providers import ProviderConfig, create_realtime
from voice_agent.retrieval import HybridRetriever
from voice_agent.retrieval.redaction import redact_prices
from voice_agent.robot import HttpGestureHumanoid, LoggingHumanoid
from voice_agent.tools import ToolRouter, specs


def load_dotenv(path: Path = Path(".env")) -> None:
    import os

    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provider", help="gemini-live | openai-realtime | openai-compatible")
    p.add_argument("--model")
    p.add_argument("--base-url")
    p.add_argument("--voice")
    p.add_argument("--text", action="store_true", help="Text console (OpenAI-compatible Chat Completions)")
    p.add_argument("--trace", action="store_true", help="Print retrieval results and tool calls")
    p.add_argument("--profile", type=Path, default=Path("examples/profile.json"))
    p.add_argument("--docs", type=Path, default=Path("knowledge"))
    p.add_argument("--robot", choices=["log", "http"], default="log")
    p.add_argument("--robot-url", default="http://127.0.0.1:8030")
    p.add_argument("--n-results", type=int, default=8)
    p.add_argument("--silence-ms", type=int)
    p.add_argument("--inactivity", type=int)
    p.add_argument("--redact-prices", action="store_true")
    p.add_argument("--web-search", action="store_true", help="Gemini only: Google Search grounding")
    p.add_argument("--no-embeddings", action="store_true", help="TF-IDF only (no model download)")
    p.add_argument("--input-device", type=int)
    p.add_argument("--output-device", type=int)
    p.add_argument("--print-prompt", action="store_true")
    return p.parse_args()


async def text_console(agent):
    print("Text console - empty line to quit, '/reset' for a new visitor.")
    while True:
        try:
            q = input("\nyou> ").strip()
        except EOFError:
            break
        if not q:
            break
        if q == "/reset":
            agent.reset()
            continue
        print(f"bot> {await agent.ask(q)}")


def main():
    load_dotenv()
    a = parse_args()
    redact = redact_prices if a.redact_prices else None
    profile = Profile.load(a.profile) if a.profile.exists() else Profile()
    instruction = build_system_instruction(profile, redact)
    if a.print_prompt:
        print(instruction)
        return

    cfg = ProviderConfig.from_env(provider="openai-compatible" if a.text and not a.provider else a.provider,
                                  model=a.model, base_url=a.base_url, voice=a.voice,
                                  silence_ms=a.silence_ms, inactivity_s=a.inactivity,
                                  enable_web_search=a.web_search or None)
    robot = HttpGestureHumanoid(a.robot_url) if a.robot == "http" else LoggingHumanoid()
    retriever = HybridRetriever(a.docs, cache_path=Path(".cache/embeddings.pkl"), redact=redact,
                                use_embeddings=not a.no_embeddings)
    router = ToolRouter(retriever, robot, n_results=a.n_results, trace=a.trace)

    if a.text:
        from voice_agent.providers.openai_compatible import TextAgent

        agent = TextAgent(cfg, instruction, router, specs(), trace=a.trace)
        print(f"[text] {cfg.base_url}  model={cfg.model}")
        asyncio.run(text_console(agent))
        return

    from voice_agent.audio import mic_task, speaker_task

    session = create_realtime(cfg, instruction, router, robot, specs())
    print(f"[voice] provider={cfg.provider}  model={cfg.model}")
    asyncio.run(session.run(mic_task(a.input_device, session.input_rate),
                            speaker_task(a.output_device, session.output_rate)))


if __name__ == "__main__":
    main()
