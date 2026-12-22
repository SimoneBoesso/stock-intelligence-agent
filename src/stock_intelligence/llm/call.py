"""LLM client: Groq for official runs, local Ollama for development.

Choose with environment variables (``.env`` or the command line):

    LLM_PROVIDER=groq    (default)  model openai/gpt-oss-20b, needs GROQ_API_KEY
    LLM_PROVIDER=ollama             model qwen2.5:7b-instruct, local, no limits
    LLM_MODEL=...                   override the model of the chosen provider

Every saved result stores the model name, so runs made with different models are
never mixed by accident. Official numbers (README) = Groq only.
"""

import logging
import os
import re
import time

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
from pydantic import BaseModel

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
MAX_COMPLETION_TOKENS = 16_384  # structured replies: room for the reasoning and the JSON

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


def strict_schema(model: type[BaseModel]) -> dict:
    """``response_format`` that forces the reply to follow a pydantic model.

    Strict mode wants every property required and no extra ones, at every level.
    """
    schema = model.model_json_schema()

    def tighten(node) -> None:
        if isinstance(node, dict):
            node.pop("default", None)
            if "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            for value in node.values():
                tighten(value)
        elif isinstance(node, list):
            for value in node:
                tighten(value)

    tighten(schema)
    return {"type": "json_schema", "json_schema": {"name": model.__name__, "strict": True, "schema": schema}}


def extract_json(text: str) -> str:
    """Pull a JSON object out of an LLM reply (handles ```json fences)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        return fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    raise ValueError("No JSON object found in LLM response")


def call_llm(prompt: str, response_format: dict | None = None, model: str = MODEL_NAME) -> str:
    """The text of the reply ("" if the model returned none: the reason is in the log)."""
    global requests_sent
    options = {}
    if response_format is not None:
        options = {"response_format": response_format, "max_completion_tokens": MAX_COMPLETION_TOKENS}
    client = _client()
    for attempt in range(1, MAX_RETRIES + 1):
        requests_sent += 1
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                **options,
            )
            choice = resp.choices[0]
            if not choice.message.content:
                logger.warning("empty reply from %s: finish_reason=%s usage=%s", model,
                               choice.finish_reason, resp.usage)
            return choice.message.content or ""
        except RateLimitError as err:
            wait = _retry_after(err)
            if wait > MAX_WAIT_SECONDS or attempt == MAX_RETRIES:
                raise DailyLimitError(
                    f"{PROVIDER}/{model} rate limited (retry-after {wait:.0f}s)"
                ) from err
            logger.warning("rate limit %s/%s: sleep %.0fs (attempt %d)", PROVIDER, model, wait, attempt)
            print(f"  rate limit → sleep {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")
