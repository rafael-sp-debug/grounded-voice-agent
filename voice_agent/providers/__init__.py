"""Provider registry. Add a provider by writing an adapter and registering it here."""

from .base import ProviderConfig, RealtimeSession

REALTIME = {
    "gemini-live": ("voice_agent.providers.gemini_live", "GeminiLiveSession"),
    "openai-realtime": ("voice_agent.providers.openai_realtime", "OpenAIRealtimeSession"),
}
TEXT = {"openai-compatible"}


def create_realtime(cfg: ProviderConfig, system_instruction, router, robot, specs) -> RealtimeSession:
    """Import lazily: only the SDK of the provider in use has to be installed."""
    import importlib

    if cfg.provider not in REALTIME:
        raise SystemExit(f"'{cfg.provider}' is not a realtime provider. Choose one of: {', '.join(REALTIME)}"
                         f" (or use --text with 'openai-compatible').")
    module, cls = REALTIME[cfg.provider]
    return getattr(importlib.import_module(module), cls)(cfg, system_instruction, router, robot, specs)


__all__ = ["ProviderConfig", "RealtimeSession", "REALTIME", "TEXT", "create_realtime"]
