"""Thin wrapper over any OpenAI-compatible chat API (Gemini, OpenAI, Groq, ...)."""
import threading
import time

from openai import OpenAI

from app import config


class LLM:
    def __init__(self):
        if not config.LLM_API_KEY:
            raise RuntimeError("LLM_API_KEY is empty. Copy .env.example to .env and add your key.")
        self._client = OpenAI(
            api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL, max_retries=4, timeout=60
        )
        self._lock = threading.Lock()
        self._next_call = 0.0

    def _throttle(self):
        if config.LLM_RPM <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_call - now)
            self._next_call = max(now, self._next_call) + 60 / config.LLM_RPM
        time.sleep(wait)

    def chat(self, messages, tools):
        self._throttle()
        return self._client.chat.completions.create(
            model=config.LLM_MODEL, messages=messages, tools=tools, tool_choice="auto"
        )

    def list_models(self) -> list[str]:
        return [m.id for m in self._client.models.list()]
