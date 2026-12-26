"""Server-side LLM transcript correction (OpenAI-compatible HTTP client).

The corrector is a tail module after ASR: it sends the raw transcript plus
optional context/glossary to a configured chat-completions endpoint and returns
the corrected text. It never loads local model weights and only depends on the
standard library. Any transport/parse/validation failure raises
``LlmCorrectionError`` so the engine can keep the original ASR text.
"""

from __future__ import annotations

import json
import os
import re
import socket
import urllib.error
import urllib.request
from dataclasses import replace
from typing import Any, Callable, Dict, Optional, Sequence, Tuple
from urllib.parse import urlparse

from ..config import EngineConfig
from ..prompts import build_user_message, load_system_prompt
from ..types import CorrectionContext

Transport = Callable[
    [str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]
]

_MAX_CONTEXT_CHARS = 240


class LlmCorrectionError(RuntimeError):
    """Raised when the configured LLM server request or response is invalid."""


def _post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout_s: float,
) -> Dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        raw = response.read()
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LlmCorrectionError("LLM server returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise LlmCorrectionError("LLM server returned a non-object JSON response")
    return parsed


def _clean_url(base_url: str) -> Tuple[str, str]:
    cleaned = str(base_url or "").strip()
    if not cleaned:
        raise ValueError("llm_base_url must not be empty")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("llm_base_url must not contain whitespace")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("llm_base_url must be an http(s) URL with a host")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            "llm_base_url must not embed credentials; use llm_api_key_env instead"
        )
    endpoint = cleaned.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = endpoint + "/chat/completions"
    return cleaned, endpoint


def _extract_content(payload: Dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LlmCorrectionError("LLM response has no choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise LlmCorrectionError("LLM response choice is malformed")
    message = first.get("message")
    content: Any = None
    if isinstance(message, dict):
        content = message.get("content")
    if content is None:
        content = first.get("text")
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        content = "".join(parts)
    if not isinstance(content, str):
        raise LlmCorrectionError("LLM response content is missing or not text")
    return content


def _normalize_corrected(content: str, original: str) -> str:
    text = content.strip()
    if (
        text.startswith("```")
        and text.endswith("```")
        and text.count("```") == 2
    ):
        inner = text[3:-3]
        lines = inner.splitlines()
        if (
            len(lines) >= 2
            and lines[0].strip()
            and re.fullmatch(r"[A-Za-z0-9_+-]+", lines[0].strip())
        ):
            lines = lines[1:]
        text = "\n".join(lines).strip()
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        raise LlmCorrectionError("LLM returned empty corrected text")
    max_chars = max(64, len(original) * 4 + 64)
    if len(text) > max_chars:
        raise LlmCorrectionError("LLM corrected text is unexpectedly long")
    return text


class OpenAICompatibleCorrector:
    """Call an OpenAI-compatible ``/chat/completions`` server for correction."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: Optional[str] = None,
        api_key_env: str = "RVI_LLM_API_KEY",
        timeout_ms: int = 1500,
        prompt: str = "general_zh",
        temperature: float = 0.0,
        max_tokens: int = 256,
        context_turns: int = 2,
        glossary: Sequence[str] = (),
        transport: Optional[Transport] = None,
    ) -> None:
        clean_base_url, endpoint = _clean_url(base_url)
        clean_model = str(model or "").strip()
        if not clean_model:
            raise ValueError("llm_model must not be empty")
        if int(timeout_ms) <= 0:
            raise ValueError("llm_timeout_ms must be positive")
        if not (float(temperature) >= 0.0):
            raise ValueError("llm_temperature must be non-negative")
        if int(max_tokens) <= 0:
            raise ValueError("llm_max_tokens must be positive")
        if int(context_turns) < 0:
            raise ValueError("llm_context_turns must be non-negative")
        prompt_name = str(prompt or "").strip()
        system_prompt = load_system_prompt(prompt_name)

        clean_api_key = api_key
        if clean_api_key is None:
            env_name = str(api_key_env or "").strip()
            clean_api_key = os.environ.get(env_name, "") if env_name else ""
        clean_glossary = tuple(
            dict.fromkeys(
                str(term).strip()
                for term in glossary
                if str(term).strip()
            )
        )

        self.base_url = clean_base_url
        self.endpoint = endpoint
        self.model = clean_model
        self.prompt = prompt_name
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_ms = int(timeout_ms)
        self.context_turns = int(context_turns)
        self.api_key_env = str(api_key_env or "").strip()
        self._system_prompt = system_prompt
        self._glossary = clean_glossary
        self._api_key = str(clean_api_key or "").strip()
        self._transport = transport or _post_json

    def __repr__(self) -> str:
        return (
            "OpenAICompatibleCorrector("
            f"base_url={self.base_url!r}, model={self.model!r}, "
            f"prompt={self.prompt!r})"
        )

    def _effective_context(
        self, context: Optional[CorrectionContext]
    ) -> CorrectionContext:
        ctx = context or CorrectionContext()
        if self.context_turns > 0 and ctx.context:
            recent = tuple(
                str(turn)[:_MAX_CONTEXT_CHARS]
                for turn in ctx.context[-self.context_turns :]
            )
            ctx = replace(ctx, context=recent)
        else:
            ctx = replace(ctx, context=())
        glossary = ctx.glossary or self._glossary
        if glossary:
            ctx = replace(
                ctx,
                glossary=tuple(
                    dict.fromkeys(
                        str(term).strip()
                        for term in glossary
                        if str(term).strip()
                    )
                ),
            )
        return ctx

    def correct(
        self,
        text: str,
        context: Optional[CorrectionContext] = None,
    ) -> str:
        original = str(text)
        if not original.strip():
            return original
        effective = self._effective_context(context)
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {
                    "role": "user",
                    "content": build_user_message(original, effective),
                },
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "robot-voice-input/0.1.0",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            response = self._transport(
                self.endpoint,
                payload,
                headers,
                self.timeout_ms / 1000.0,
            )
        except LlmCorrectionError:
            raise
        except urllib.error.HTTPError as exc:
            code = exc.code
            try:
                exc.close()
            except Exception:
                pass
            raise LlmCorrectionError(f"LLM server returned HTTP {code}") from exc
        except urllib.error.URLError as exc:
            raise LlmCorrectionError(
                f"LLM server request failed: {exc.reason}"
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise LlmCorrectionError(
                f"LLM server request timed out after {self.timeout_ms} ms"
            ) from exc
        except Exception as exc:
            raise LlmCorrectionError(
                f"LLM request failed: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(response, dict):
            raise LlmCorrectionError("LLM server returned a non-object response")
        error = response.get("error")
        if error is not None:
            if isinstance(error, dict):
                msg = str(error.get("message", error))[:200]
            else:
                msg = str(error)[:200]
            raise LlmCorrectionError(f"LLM server error: {msg}")
        return _normalize_corrected(_extract_content(response), original)


def build_llm_corrector(
    config: EngineConfig,
    *,
    api_key: Optional[str] = None,
    transport: Optional[Transport] = None,
) -> Optional[OpenAICompatibleCorrector]:
    """Create the configured server-side corrector, or ``None`` if disabled."""
    if not config.llm_correction_enabled:
        return None
    return OpenAICompatibleCorrector(
        base_url=config.llm_base_url,
        model=config.llm_model,
        api_key=api_key,
        api_key_env=config.llm_api_key_env,
        timeout_ms=config.llm_timeout_ms,
        prompt=config.llm_prompt,
        temperature=config.llm_temperature,
        max_tokens=config.llm_max_tokens,
        context_turns=config.llm_context_turns,
        glossary=config.llm_glossary,
        transport=transport,
    )


__all__ = [
    "LlmCorrectionError",
    "OpenAICompatibleCorrector",
    "Transport",
    "build_llm_corrector",
]
