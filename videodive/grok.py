"""Backward-compatible Grok wrapper over OpenAICompatVision and shared protocol helpers."""

from __future__ import annotations

import os
from typing import Any

from . import providers
from .protocol import (
    SYSTEM,
    build_system_prompt,
    format_step_prompt,
    parse_decision,
)
from .providers import OpenAICompatVision, httpx

__all__ = [
    "SYSTEM",
    "build_system_prompt",
    "format_step_prompt",
    "parse_decision",
    "GrokVision",
    "httpx",
]


class GrokVision(OpenAICompatVision):
    """xAI Grok (OpenAI-compatible) vision adapter with streaming and keep-alive."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        timeout: float = 45.0,
        detail: str = "high",
        normalized_coords: bool = False,
        stream: bool = True,
        client: Any = None,
    ):
        preset = providers.PRESETS["grok"]
        resolved_model = model or os.environ.get("GROK_MODEL", preset.model)
        resolved_key = api_key or os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY")
        resolved_url = base_url or os.environ.get("XAI_BASE_URL", preset.base_url)
        super().__init__(
            model=resolved_model,
            base_url=resolved_url,
            api_key=resolved_key,
            env_hint="XAI_API_KEY",
            requires_key=True,
            timeout=timeout,
            detail=detail,
            normalized_coords=normalized_coords,
            direct=False,
            stream=stream,
            client=client,
        )
