"""Chat models for the agents: Groq for real runs, local Ollama for development.

Choose with environment variables (``.env`` or the command line):

    LLM_PROVIDER=groq    (default)  needs GROQ_API_KEY
    LLM_PROVIDER=ollama             local, no limits, much weaker
    LLM_MODEL_LARGE=... / LLM_MODEL_SMALL=...   override the models of the chosen provider

Two sizes: ``large`` for the agents that judge (analyst, bull, bear, judge), ``small`` for simple
steps. Every saved analysis stores the model names.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "models": {"large": "openai/gpt-oss-120b", "small": "openai/gpt-oss-20b"},
    },
    "ollama": {
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key_env": None,  # Ollama ignores the key
        "models": {"large": "qwen2.5:7b-instruct", "small": "qwen2.5:7b-instruct"},
    },
}
MAX_RETRIES = 4  # the client waits and retries on rate limits and server errors
TIMEOUT_SECONDS = 120
MAX_COMPLETION_TOKENS = 16_384  # gpt-oss reasons before answering: room for the reasoning and the JSON


def provider() -> str:
    name = os.getenv("LLM_PROVIDER", "groq").lower()
    if name not in PROVIDERS:
        raise RuntimeError(f"LLM_PROVIDER must be one of {list(PROVIDERS)}, got {name!r}")
    return name


def model_name(size: str = "large") -> str:
    return os.getenv(f"LLM_MODEL_{size.upper()}", PROVIDERS[provider()]["models"][size])


def chat_model(size: str = "large", temperature: float = 0.0) -> ChatOpenAI:
    """A LangChain chat model; Groq and Ollama both speak the OpenAI API."""
    cfg = PROVIDERS[provider()]
    key = os.getenv(cfg["api_key_env"]) if cfg["api_key_env"] else "ollama"
    if not key:
        raise RuntimeError(f"Set {cfg['api_key_env']} in .env")
    return ChatOpenAI(model=model_name(size), base_url=cfg["base_url"], api_key=key, temperature=temperature,
                      max_retries=MAX_RETRIES, timeout=TIMEOUT_SECONDS,
                      max_completion_tokens=MAX_COMPLETION_TOKENS)
