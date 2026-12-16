"""LLM client: Groq for official runs, local Ollama for development.

Choose with environment variables (``.env`` or the command line):

    LLM_PROVIDER=groq    (default)  model openai/gpt-oss-20b, needs GROQ_API_KEY
    LLM_PROVIDER=ollama             model qwen2.5:7b-instruct, local, no limits
    LLM_MODEL=...                   override the model of the chosen provider

Every forecast row stores MODEL_NAME, so runs made with different models are
never mixed by accident. Official numbers (README, track record) = Groq only.
"""

import logging
import os
import time

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

load_dotenv()
logger = logging.getLogger(__name__)

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-20b",
    },
    "ollama": {
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key_env": None,  # Ollama ignores the key
        "model": "qwen2.5:7b-instruct",
    },
}

PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
if PROVIDER not in PROVIDERS:
    raise SystemExit(f"LLM_PROVIDER must be one of {list(PROVIDERS)}, got {PROVIDER!r}")
_CFG = PROVIDERS[PROVIDER]
MODEL_NAME = os.getenv("LLM_MODEL", _CFG["model"])

# Wait on short rate limits (per-minute); give up on long ones (daily cap)
# so a batch job fails fast instead of hanging for hours.
MAX_WAIT_SECONDS = int(os.getenv("LLM_MAX_WAIT_SECONDS", "90"))
MAX_RETRIES = 3

requests_sent = 0  # by this process; lets batch jobs stay under a request budget


class DailyLimitError(RuntimeError):
    """Provider asked to wait longer than MAX_WAIT_SECONDS: quota is exhausted."""


def _client() -> OpenAI:
    key = os.getenv(_CFG["api_key_env"]) if _CFG["api_key_env"] else "ollama"
    return OpenAI(api_key=key, base_url=_CFG["base_url"], timeout=120)


def _retry_after(err: RateLimitError) -> float:
    try:
        return float(err.response.headers.get("retry-after", 60))
    except (AttributeError, TypeError, ValueError):
        return 60.0


def call_llm(prompt: str) -> str:
    global requests_sent
    client = _client()
    for attempt in range(1, MAX_RETRIES + 1):
        requests_sent += 1
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            return resp.choices[0].message.content
        except RateLimitError as err:
            wait = _retry_after(err)
            if wait > MAX_WAIT_SECONDS or attempt == MAX_RETRIES:
                raise DailyLimitError(
                    f"{PROVIDER}/{MODEL_NAME} rate limited (retry-after {wait:.0f}s)"
                ) from err
            logger.warning("rate limit %s/%s: sleep %.0fs (attempt %d)", PROVIDER, MODEL_NAME, wait, attempt)
            print(f"  rate limit → sleep {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")
