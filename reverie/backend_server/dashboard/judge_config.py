"""
judge_config.py — pluggable / cross-provider judge selection.

This is what makes the demo paper's "pluggable, cross-provider judge"
concrete: four selectable profiles, each resolving to a chat_fn(prompt)->str
compatible with the chat_fn parameter threaded through
measurement.micro.compute_micro_summary (see micro.py's
_llm_planning_plausibility_score / _llm_response_naturalness_score).
Nothing here mutates the module-level OpenAI client used by the experiment
runner — every profile builds its own client on demand.
"""
from dataclasses import dataclass

from dashboard._paths import BACKEND  # noqa: F401  (import side effect: puts BACKEND on sys.path)

from persona.prompt_template import gpt_structure

OLLAMA_BASE_URL_DEFAULT = "http://localhost:11434/v1"
OLLAMA_MODEL_DEFAULT = "gemma4:e4b"  # Gemma 4, on-device default size (released Apr 2026)
ANTHROPIC_MODEL_DEFAULT = "claude-haiku-4-5-20251001"


@dataclass(frozen=True)
class JudgeProfile:
    key: str
    label: str
    needs_key: bool
    needs_network: bool
    description: str


PROFILES = [
    JudgeProfile(
        key="replay", label="Replay (default, no calls)",
        needs_key=False, needs_network=False,
        description="Shows the planning-plausibility / naturalness scores "
                     "already computed for this run. No API key, no network "
                     "call — the safe default for a live demo.",
    ),
    JudgeProfile(
        key="openai", label="OpenAI model swap",
        needs_key=True, needs_network=True,
        description="Re-score with a different OpenAI chat model, via the "
                     "same client used by the measurement pipeline.",
    ),
    JudgeProfile(
        key="local", label="Local (Ollama + Gemma)",
        needs_key=False, needs_network=True,
        description="Re-score with a local open-weights model served through "
                     "an OpenAI-compatible endpoint — no API key, no cost.",
    ),
    JudgeProfile(
        key="anthropic", label="Anthropic (bring your own key)",
        needs_key=True, needs_network=True,
        description="Re-score with a frontier Anthropic model as an "
                     "independent, differently-trained cross-check.",
    ),
]

PROFILES_BY_KEY = {p.key: p for p in PROFILES}


def build_chat_fn(profile_key, *, openai_model=None, openai_api_key=None,
                   local_base_url=None, local_model=None,
                   anthropic_model=None, anthropic_api_key=None):
    """
    Resolve a judge profile to a callable chat_fn(prompt) -> response_text.

    Returns (chat_fn, error). chat_fn is None for "replay" (meaning: don't
    re-score, read stored scores) or when required configuration is
    missing — in which case `error` explains what to provide.
    """
    if profile_key == "replay":
        return None, None

    if profile_key == "openai":
        if not (openai_api_key or gpt_structure.openai_api_key):
            return None, "OPENAI_API_KEY not set — enter a key to use this profile."
        model = openai_model or "gpt-4o-mini"
        client = gpt_structure.build_chat_client(api_key=openai_api_key)
        return (lambda prompt: gpt_structure.chat_completion_with(client, model, prompt)), None

    if profile_key == "local":
        base_url = local_base_url or OLLAMA_BASE_URL_DEFAULT
        model = local_model or OLLAMA_MODEL_DEFAULT
        client = gpt_structure.build_chat_client(base_url=base_url, api_key="ollama")
        return (lambda prompt: gpt_structure.chat_completion_with(client, model, prompt)), None

    if profile_key == "anthropic":
        if not anthropic_api_key:
            return None, "Anthropic API key required for this profile."
        try:
            import anthropic
        except ImportError:
            return None, "The 'anthropic' package is not installed in this environment."
        model = anthropic_model or ANTHROPIC_MODEL_DEFAULT
        client = anthropic.Anthropic(api_key=anthropic_api_key)

        def _anthropic_chat_fn(prompt):
            resp = client.messages.create(
                model=model, max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.content[0].text

        return _anthropic_chat_fn, None

    return None, f"Unknown judge profile: {profile_key}"
