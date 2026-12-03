"""Gemini connection: tool-calling chat and embeddings, with waiting and retrying on rate limits.

Settings come from .env:
    GEMINI_API_KEY   your key from aistudio.google.com (never commit it)
    GEMINI_MODEL     chat model, default gemini-4-hydrogen
    EMBEDDING_MODEL  embedding model for semantic search; default gemini-embedding-001 (matches the
                     dataset's stored vectors); "off" switches semantic search off
"""
from __future__ import annotations
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any


class LLMUnavailable(RuntimeError):
    """Gemini could not be reached (no key, rate limit that did not clear, network error)."""


class QuotaExhausted(LLMUnavailable):
    """The free daily request limit of the current model is used up (resets at 9:00 German time)."""


@dataclass
class Reply:
    text: str = ""
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    raw: Any = None  # the model's message, appended to the conversation as-is


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Use the wait time Google suggests in a 429 error if there is one, else back off."""
    match = re.search(r"retry in ([\d.]+)s|retryDelay['\"]?: ?['\"]?(\d+)", str(exc))
    if match:
        return min(float(match.group(1) or match.group(2)) + 1, 60)
    return [5, 15, 40][min(attempt, 2)]


class GeminiLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None,
                 embedding_model: str | None = None, max_retries: int = 3):
        from google import genai
        from google.genai import types
        self.types = types
        key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not key:
            raise LLMUnavailable("GEMINI_API_KEY is not set in .env")
        self.client = genai.Client(api_key=key)
        # Free-tier limits are per model (e.g. 20 requests a day), so several models can be listed in .env:
        # GEMINI_MODELS=gemini-4-hydrogen,gemini-3.5-flash-lite  -> the next one is used when one runs out.
        listed = model or os.getenv("GEMINI_MODELS", "").strip() or os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
        self.models = [m.strip() for m in listed.split(",") if m.strip()]
        self.model = self.models[0]
        self.exhausted: list[str] = []
        # The dataset's stored vectors were made with gemini-embedding-001 (checked with check_embeddings.py,
        # similarity 1.000), so that is the default. Set EMBEDDING_MODEL=off to use keyword search only.
        if embedding_model is None:
            embedding_model = os.getenv("EMBEDDING_MODEL", "").strip() or "gemini-embedding-001"
        self.embedding_model = None if embedding_model.strip().lower() in ("", "off", "none") else embedding_model.strip()
        self.embedding_dim = int(os.getenv("EMBEDDING_DIM", "768"))
        self.max_retries = max_retries
        self.requests_made = 0

    def next_model(self) -> bool:
        """Switch to the next listed model after the current one ran out. False if none is left."""
        self.exhausted.append(self.model)
        rest = [m for m in self.models if m not in self.exhausted]
        if not rest:
            return False
        self.model = rest[0]
        return True

    # ----- conversation building blocks (Gemini's message format) -----
    def user_message(self, text: str):
        return self.types.Content(role="user", parts=[self.types.Part.from_text(text=text)])

    def tool_results_message(self, results: list[tuple[str, dict[str, Any]]]):
        parts = [self.types.Part.from_function_response(name=name, response={"result": result})
                 for name, result in results]
        return self.types.Content(role="user", parts=parts)

    # ----- calls with retry -----
    def _call(self, fn, *args, **kwargs):
        from google.genai import errors
        for attempt in range(self.max_retries + 1):
            try:
                self.requests_made += 1
                return fn(*args, **kwargs)
            except errors.ClientError as exc:
                code = getattr(exc, "code", None)
                if code == 429 and re.search(r"PerDay|per day", str(exc)):
                    raise QuotaExhausted(f"daily free limit reached for {self.model}") from exc
                if code == 404:
                    raise QuotaExhausted(f"model {self.model} is not available to this key") from exc
                if code == 429 and attempt < self.max_retries:
                    time.sleep(_retry_delay(exc, attempt))
                    continue
                raise LLMUnavailable(f"Gemini refused the request ({code})") from exc
            except errors.ServerError as exc:
                if attempt < self.max_retries:
                    time.sleep(_retry_delay(exc, attempt))
                    continue
                raise LLMUnavailable("Gemini server error") from exc
            except Exception as exc:  # network problems and the like
                raise LLMUnavailable(f"could not reach Gemini ({type(exc).__name__})") from exc

    def generate(self, messages: list, system: str, tools: list[dict] | None) -> Reply:
        t = self.types
        config = t.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            tools=[t.Tool(function_declarations=[t.FunctionDeclaration(**d) for d in tools])] if tools else None,
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
        )
        response = self._call(self.client.models.generate_content, model=self.model,
                              contents=messages, config=config)
        calls = [(c.name, dict(c.args or {})) for c in (response.function_calls or [])]
        text = ""
        if not calls:
            try:
                text = response.text or ""
            except Exception:
                text = ""
        raw = response.candidates[0].content if response.candidates else None
        return Reply(text=text.strip(), calls=calls, raw=raw)

    def embed(self, text: str) -> list[float]:
        if not self.embedding_model:
            raise LLMUnavailable("EMBEDDING_MODEL is not set")
        task = os.getenv("EMBEDDING_QUERY_TASK", "NONE").strip().upper()  # stored vectors use no task type
        config = self.types.EmbedContentConfig(output_dimensionality=self.embedding_dim,
                                               task_type=None if task in ("", "NONE") else task)
        response = self._call(self.client.models.embed_content, model=self.embedding_model,
                              contents=text, config=config)
        return list(response.embeddings[0].values)


def compact(result: Any, max_items: int = 40, max_chars: int = 12000) -> Any:
    """Shrink a tool result before sending it to the model (saves tokens on the free tier)."""
    def shrink(obj):
        if isinstance(obj, dict):
            return {k: shrink(v) for k, v in obj.items()}
        if isinstance(obj, list):
            items = [shrink(v) for v in obj[:max_items]]
            if len(obj) > max_items:
                items.append(f"... {len(obj) - max_items} more items not shown")
            return items
        return obj
    small = shrink(result)
    text = json.dumps(small, ensure_ascii=False, default=str)
    if len(text) > max_chars:
        small = shrink(json.loads(text)) if max_items <= 10 else compact(result, max_items=10, max_chars=max_chars)
    return json.loads(json.dumps(small, ensure_ascii=False, default=str))
