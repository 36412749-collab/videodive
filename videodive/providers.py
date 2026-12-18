"""Multi-provider registry, streaming HTTP adapters, Realtime WebSocket runner, and dual-brain router."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlencode

from .capture import VideoFrame, frame_diff
from .protocol import (
    StreamingActionParser,
    build_system_prompt,
    format_step_prompt,
    parse_decision,
)

try:
    import httpx  # type: ignore
except ImportError:  # pragma: no cover
    httpx = None

try:
    from websockets.asyncio.client import connect as ws_connect  # type: ignore
except ImportError:  # pragma: no cover
    ws_connect = None


def _safe_print(msg: str) -> None:
    """安全打印日志，防止非 UTF-8 控制台（如英文 Windows cp1252）抛出 UnicodeEncodeError。"""
    try:
        print(msg)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(msg.encode(enc, errors="replace").decode(enc, errors="replace"))

_HAS_H2 = importlib.util.find_spec("h2") is not None


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    kind: str  # "gemini" | "gemini-live" | "openai" | "anthropic" | "realtime-ws" | "mock"
    model: str
    base_url: str = ""
    env_key: str | None = None
    fallback_env: str | None = None
    normalized_coords: bool = True
    direct: bool = False  # True -> bypass HTTP_PROXY/HTTPS_PROXY for CN or localhost endpoints
    requires_key: bool = True
    ws_mode: str = "openai"  # "openai" | "dashscope"
    note: str = ""


PRESETS: dict[str, ProviderPreset] = {
    "gemini": ProviderPreset(
        name="gemini",
        kind="gemini",
        model="gemini-3.5-flash-lite",
        env_key="GEMINI_API_KEY",
        fallback_env="GOOGLE_API_KEY",
        normalized_coords=True,
        note="Google Gemini Interactions API（支持流式与有状态）",
    ),
    "gemini-live": ProviderPreset(
        name="gemini-live",
        kind="gemini-live",
        model="gemini-3.8-live",
        env_key="GEMINI_API_KEY",
        fallback_env="GOOGLE_API_KEY",
        normalized_coords=True,
        note="Google Gemini Live WebSocket 实时流（v1beta）",
    ),
    "openai": ProviderPreset(
        name="openai",
        kind="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-6.3",
        env_key="OPENAI_API_KEY",
        normalized_coords=False,
        note="OpenAI Chat Completions 流式（可用 --model 切任意模型）",
    ),
    "openai-realtime": ProviderPreset(
        name="openai-realtime",
        kind="realtime-ws",
        base_url="wss://api.openai.com/v1/realtime",
        model="gpt-realtime",
        env_key="OPENAI_API_KEY",
        normalized_coords=False,
        ws_mode="openai",
        note="OpenAI Realtime WebSocket 实时流",
    ),
    "grok": ProviderPreset(
        name="grok",
        kind="openai",
        base_url="https://api.x.ai/v1",
        model="grok-4.7",
        env_key="XAI_API_KEY",
        fallback_env="GROK_API_KEY",
        normalized_coords=False,
        note="xAI Grok 流式视觉接口",
    ),
    "claude": ProviderPreset(
        name="claude",
        kind="anthropic",
        base_url="https://api.anthropic.com",
        model="claude-sonnet-4-5",
        env_key="ANTHROPIC_API_KEY",
        normalized_coords=False,
        note="Anthropic 原生 Messages API 流式",
    ),
    "deepseek": ProviderPreset(
        name="deepseek",
        kind="openai",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-flash",
        env_key="DEEPSEEK_API_KEY",
        normalized_coords=True,
        direct=True,
        note="DeepSeek 原生视觉模型（国内直连，绕过代理；建议 --resolution high/medium 勿用 low）",
    ),
    "qwen": ProviderPreset(
        name="qwen",
        kind="openai",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen-vl-plus",
        env_key="DASHSCOPE_API_KEY",
        normalized_coords=True,
        direct=True,
        note="阿里云百炼通义千问视觉（国内直连）",
    ),
    "qwen-live": ProviderPreset(
        name="qwen-live",
        kind="realtime-ws",
        base_url="wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
        model="qwen3.8-omni-flash-realtime",
        env_key="DASHSCOPE_API_KEY",
        normalized_coords=True,
        direct=True,
        ws_mode="dashscope",
        note="阿里云百炼 Qwen-Omni WebSocket 实时视频流（国内直连）",
    ),
    "doubao": ProviderPreset(
        name="doubao",
        kind="openai",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        model="doubao-seed-1-6-vision",
        env_key="ARK_API_KEY",
        normalized_coords=True,
        direct=True,
        note="火山方舟豆包视觉（国内直连，需用 --model 填推理接入点/模型ID）",
    ),
    "zhipu": ProviderPreset(
        name="zhipu",
        kind="openai",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        model="glm-4v-flash",
        env_key="ZHIPU_API_KEY",
        normalized_coords=True,
        direct=True,
        note="智谱 GLM 视觉（国内直连）",
    ),
    "kimi": ProviderPreset(
        name="kimi",
        kind="openai",
        base_url="https://api.moonshot.cn/v1",
        model="moonshot-v1-8k-vision-preview",
        env_key="MOONSHOT_API_KEY",
        normalized_coords=True,
        direct=True,
        note="月之暗面 Kimi 视觉（国内直连）",
    ),
    "openrouter": ProviderPreset(
        name="openrouter",
        kind="openai",
        base_url="https://openrouter.ai/api/v1",
        model="google/gemini-3.5-flash-lite",
        env_key="OPENROUTER_API_KEY",
        normalized_coords=True,
        note="OpenRouter 聚合网关（覆盖数百家大模型）",
    ),
    "siliconflow": ProviderPreset(
        name="siliconflow",
        kind="openai",
        base_url="https://api.siliconflow.cn/v1",
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        env_key="SILICONFLOW_API_KEY",
        normalized_coords=True,
        direct=True,
        note="硅基流动（国内直连）",
    ),
    "ollama": ProviderPreset(
        name="ollama",
        kind="openai",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen3-vl:8b",
        env_key=None,
        normalized_coords=True,
        direct=True,
        requires_key=False,
        note="本机 Ollama（零代理延迟，适合本地 GPU）",
    ),
    "vllm": ProviderPreset(
        name="vllm",
        kind="openai",
        base_url="http://127.0.0.1:8000/v1",
        model="default",
        env_key="VLLM_API_KEY",
        normalized_coords=True,
        direct=True,
        requires_key=False,
        note="本机/局域网 vLLM / SGLang OpenAI 兼容服务",
    ),
    "lmstudio": ProviderPreset(
        name="lmstudio",
        kind="openai",
        base_url="http://127.0.0.1:1234/v1",
        model="local-model",
        env_key=None,
        normalized_coords=True,
        direct=True,
        requires_key=False,
        note="本机 LM Studio（零代理延迟）",
    ),
    "custom": ProviderPreset(
        name="custom",
        kind="openai",
        base_url="http://127.0.0.1:8000/v1",
        model="default",
        env_key="OPENAI_API_KEY",
        normalized_coords=True,
        direct=False,
        requires_key=False,
        note="任意 OpenAI 兼容端点（配合 --base-url / --model / --api-key-env）",
    ),
    "mock": ProviderPreset(
        name="mock",
        kind="mock",
        model="mock",
        normalized_coords=False,
        requires_key=False,
        note="离线模拟后端（无需网络与密钥）",
    ),
}


def resolve_api_key(
    explicit: str | None,
    env_name: str | None,
    fallback_env: str | None = None,
) -> str | None:
    if explicit:
        return explicit
    if env_name:
        val = os.environ.get(env_name)
        if val:
            return val
    if fallback_env:
        val = os.environ.get(fallback_env)
        if val:
            return val
    return None


def format_provider_table() -> str:
    lines = ["name             kind         direct  coords    env_key             default_model"]
    lines.append("-" * 92)
    for preset in PRESETS.values():
        env = preset.env_key or "(none)"
        coords = "norm1000" if preset.normalized_coords else "pixel"
        direct = "yes" if preset.direct else "proxy"
        lines.append(
            f"{preset.name:<16} {preset.kind:<12} {direct:<7} {coords:<9} {env:<19} {preset.model}"
        )
    return "\n".join(lines)


def _require_httpx() -> None:
    if httpx is None:
        raise RuntimeError("未安装 httpx，请先运行: pip install httpx")


class OpenAICompatVision:
    """Universal OpenAI-compatible Chat Completions adapter with SSE stream-and-act."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        *,
        env_hint: str = "OPENAI_API_KEY",
        requires_key: bool = True,
        timeout: float = 45.0,
        detail: str = "high",
        normalized_coords: bool = True,
        direct: bool = False,
        stream: bool = True,
        extra_headers: dict[str, str] | None = None,
        client: Any = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.env_hint = env_hint
        self.requires_key = requires_key
        self.timeout = float(timeout)
        self.detail = detail
        self.normalized_coords = normalized_coords
        self.direct = direct
        self.stream = stream
        self.extra_headers = dict(extra_headers or {})
        self.last_model_ms = 0.0
        self.last_ttfa_ms = 0.0
        self._client = client

    @property
    def ready(self) -> bool:
        return (not self.requires_key) or bool(self.api_key or self._client is not None)

    @property
    def key_hint(self) -> str:
        return f"没有 {self.env_hint}，接不上 {self.model}"

    def _get_client(self) -> Any:
        if self._client is None:
            _require_httpx()
            self._client = httpx.Client(
                timeout=self.timeout,
                trust_env=not self.direct,
                http2=_HAS_H2 and self.base_url.startswith("https://"),
            )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            finally:
                self._client = None

    def __enter__(self) -> OpenAICompatVision:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_payload(
        self,
        frame: VideoFrame,
        task: str,
        *,
        history: list[str] | None,
        uia_text: str,
        stream_ndjson: bool,
    ) -> dict[str, Any]:
        return {
            "model": self.model,
            "temperature": 0,
            "stream": stream_ndjson,
            "messages": [
                {
                    "role": "system",
                    "content": build_system_prompt(
                        normalized=self.normalized_coords,
                        stream_ndjson=stream_ndjson,
                        has_uia=bool(uia_text),
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64," + base64.b64encode(frame.jpeg).decode("ascii"),
                                "detail": self.detail,
                            },
                        },
                        {
                            "type": "text",
                            "text": format_step_prompt(
                                frame,
                                task,
                                history=history,
                                normalized=self.normalized_coords,
                                uia_text=uia_text,
                            ),
                        },
                    ],
                },
            ],
        }

    def decide(
        self,
        frame: VideoFrame,
        task: str,
        *,
        history: list[str] | None = None,
        uia_text: str = "",
    ) -> dict[str, Any]:
        return self.decide_stream(frame, task, history=history, uia_text=uia_text, on_action=None)

    def decide_stream(
        self,
        frame: VideoFrame,
        task: str,
        *,
        history: list[str] | None = None,
        uia_text: str = "",
        on_action: Callable[[dict[str, Any]], bool] | None = None,
    ) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError(self.key_hint)
        use_stream = self.stream and on_action is not None
        url = self.base_url + "/chat/completions"
        payload = self._build_payload(
            frame, task, history=history, uia_text=uia_text, stream_ndjson=use_stream
        )
        client = self._get_client()
        self.last_ttfa_ms = 0.0
        t0 = time.perf_counter()

        if not use_stream:
            try:
                resp = client.post(url, json=payload, headers=self._headers())
            except Exception as exc:
                raise RuntimeError(f"模型接口请求失败 ({self.model}): {exc}") from exc
            self.last_model_ms = (time.perf_counter() - t0) * 1000.0
            self.last_ttfa_ms = self.last_model_ms
            if resp.status_code >= 400:
                raise RuntimeError(f"模型接口 {resp.status_code} ({self.model}): {resp.text[:500]}")
            body = resp.json()
            choices = body.get("choices") if isinstance(body, dict) else None
            if not choices:
                raise ValueError(f"模型接口未返回 choices: {str(body)[:200]}")
            message = choices[0].get("message") or {}
            return parse_decision(message.get("content"))

        parser = StreamingActionParser()
        stopped = False
        try:
            with client.stream("POST", url, json=payload, headers=self._headers()) as resp:
                if resp.status_code >= 400:
                    detail = resp.read().decode("utf-8", errors="replace")[:500]
                    raise RuntimeError(f"模型接口 {resp.status_code} ({self.model}): {detail}")
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text_chunk = delta.get("content")
                    if not isinstance(text_chunk, str) or not text_chunk:
                        continue
                    for action in parser.feed(text_chunk):
                        if self.last_ttfa_ms == 0.0:
                            self.last_ttfa_ms = (time.perf_counter() - t0) * 1000.0
                        if on_action is not None and on_action(action) is False:
                            stopped = True
                            break
                    if stopped:
                        break
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"流式请求失败 ({self.model}): {exc}") from exc

        if not stopped:
            for action in parser.flush():
                if self.last_ttfa_ms == 0.0:
                    self.last_ttfa_ms = (time.perf_counter() - t0) * 1000.0
                if on_action is not None and on_action(action) is False:
                    break

        self.last_model_ms = (time.perf_counter() - t0) * 1000.0
        if self.last_ttfa_ms == 0.0:
            self.last_ttfa_ms = self.last_model_ms
        say = parser.say if (parser.say or parser.actions) else parser.raw_text.strip()[:120]
        return {"say": say, "actions": parser.actions}


class AnthropicVision:
    """Native Anthropic Messages API adapter with SSE stream-and-act."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-5",
        base_url: str = "https://api.anthropic.com",
        api_key: str | None = None,
        *,
        env_hint: str = "ANTHROPIC_API_KEY",
        timeout: float = 45.0,
        normalized_coords: bool = False,
        direct: bool = False,
        stream: bool = True,
        max_tokens: int = 1024,
        client: Any = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.env_hint = env_hint
        self.timeout = float(timeout)
        self.normalized_coords = normalized_coords
        self.direct = direct
        self.stream = stream
        self.max_tokens = int(max_tokens)
        self.last_model_ms = 0.0
        self.last_ttfa_ms = 0.0
        self._client = client

    @property
    def ready(self) -> bool:
        return bool(self.api_key or self._client is not None)

    @property
    def key_hint(self) -> str:
        return f"没有 {self.env_hint}，接不上 {self.model}"

    def _get_client(self) -> Any:
        if self._client is None:
            _require_httpx()
            self._client = httpx.Client(
                timeout=self.timeout,
                trust_env=not self.direct,
                http2=_HAS_H2 and self.base_url.startswith("https://"),
            )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            finally:
                self._client = None

    def __enter__(self) -> AnthropicVision:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": self.api_key or "",
            "anthropic-version": "2023-06-01",
        }

    def decide(
        self,
        frame: VideoFrame,
        task: str,
        *,
        history: list[str] | None = None,
        uia_text: str = "",
    ) -> dict[str, Any]:
        return self.decide_stream(frame, task, history=history, uia_text=uia_text, on_action=None)

    def decide_stream(
        self,
        frame: VideoFrame,
        task: str,
        *,
        history: list[str] | None = None,
        uia_text: str = "",
        on_action: Callable[[dict[str, Any]], bool] | None = None,
    ) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError(self.key_hint)
        use_stream = self.stream and on_action is not None
        url = self.base_url + "/v1/messages"
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "stream": use_stream,
            "system": build_system_prompt(
                normalized=self.normalized_coords,
                stream_ndjson=use_stream,
                has_uia=bool(uia_text),
            ),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": base64.b64encode(frame.jpeg).decode("ascii"),
                            },
                        },
                        {
                            "type": "text",
                            "text": format_step_prompt(
                                frame,
                                task,
                                history=history,
                                normalized=self.normalized_coords,
                                uia_text=uia_text,
                            ),
                        },
                    ],
                }
            ],
        }
        client = self._get_client()
        self.last_ttfa_ms = 0.0
        t0 = time.perf_counter()

        if not use_stream:
            try:
                resp = client.post(url, json=payload, headers=self._headers())
            except Exception as exc:
                raise RuntimeError(f"Anthropic 接口请求失败 ({self.model}): {exc}") from exc
            self.last_model_ms = (time.perf_counter() - t0) * 1000.0
            self.last_ttfa_ms = self.last_model_ms
            if resp.status_code >= 400:
                raise RuntimeError(f"Anthropic 接口 {resp.status_code} ({self.model}): {resp.text[:500]}")
            body = resp.json()
            return parse_decision(body.get("content"))

        parser = StreamingActionParser()
        stopped = False
        try:
            with client.stream("POST", url, json=payload, headers=self._headers()) as resp:
                if resp.status_code >= 400:
                    detail = resp.read().decode("utf-8", errors="replace")[:500]
                    raise RuntimeError(f"Anthropic 接口 {resp.status_code} ({self.model}): {detail}")
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    try:
                        event = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "content_block_delta":
                        delta = event.get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            for action in parser.feed(delta["text"]):
                                if self.last_ttfa_ms == 0.0:
                                    self.last_ttfa_ms = (time.perf_counter() - t0) * 1000.0
                                if on_action is not None and on_action(action) is False:
                                    stopped = True
                                    break
                    elif event.get("type") == "message_stop":
                        break
                    if stopped:
                        break
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Anthropic 流式请求失败 ({self.model}): {exc}") from exc

        if not stopped:
            for action in parser.flush():
                if self.last_ttfa_ms == 0.0:
                    self.last_ttfa_ms = (time.perf_counter() - t0) * 1000.0
                if on_action is not None and on_action(action) is False:
                    break

        self.last_model_ms = (time.perf_counter() - t0) * 1000.0
        if self.last_ttfa_ms == 0.0:
            self.last_ttfa_ms = self.last_model_ms
        say = parser.say if (parser.say or parser.actions) else parser.raw_text.strip()[:120]
        return {"say": say, "actions": parser.actions}


class RealtimeWSRunner:
    """Generic WebSocket Realtime runner for OpenAI Realtime and DashScope Qwen-Omni."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        *,
        env_hint: str = "OPENAI_API_KEY",
        mode: str = "openai",  # "openai" | "dashscope"
        normalized_coords: bool = True,
        direct: bool = False,
        timeout: float = 30.0,
        push_interval: float = 0.5,
        min_diff: float = 1.5,
        connect_fn: Any = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.env_hint = env_hint
        self.mode = mode
        self.normalized_coords = normalized_coords
        self.direct = direct
        self.timeout = max(3.0, float(timeout))
        self.push_interval = max(0.2, float(push_interval))
        self.min_diff = max(0.0, float(min_diff))
        self._connect_fn = connect_fn

    @property
    def ready(self) -> bool:
        return bool(self.api_key or self._connect_fn is not None)

    @property
    def key_hint(self) -> str:
        return f"没有 {self.env_hint}，接不上 {self.model}"

    def _ws_uri(self) -> str:
        sep = "&" if "?" in self.base_url else "?"
        return f"{self.base_url}{sep}{urlencode({'model': self.model})}"

    def run(
        self,
        video: Any,
        task: str,
        *,
        steps: int,
        execute_decision: Callable[[int, VideoFrame, dict[str, Any], float], tuple[list[str], bool]],
    ) -> int:
        return asyncio.run(
            self._run_async(video=video, task=task, steps=steps, execute_decision=execute_decision)
        )

    async def _send_frame(self, ws: Any, frame: VideoFrame, prompt: str | None = None) -> None:
        b64 = base64.b64encode(frame.jpeg).decode("ascii")
        if self.mode == "dashscope":
            await ws.send(json.dumps({"type": "input_image_buffer.append", "image": b64}))
            if prompt:
                await ws.send(
                    json.dumps(
                        {
                            "type": "conversation.item.create",
                            "item": {
                                "type": "message",
                                "role": "user",
                                "content": [{"type": "input_text", "text": prompt}],
                            },
                        },
                        ensure_ascii=False,
                    )
                )
        else:
            content: list[dict[str, Any]] = [
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"}
            ]
            if prompt:
                content.append({"type": "input_text", "text": prompt})
            await ws.send(
                json.dumps(
                    {
                        "type": "conversation.item.create",
                        "item": {"type": "message", "role": "user", "content": content},
                    },
                    ensure_ascii=False,
                )
            )

    async def _run_async(
        self,
        *,
        video: Any,
        task: str,
        steps: int,
        execute_decision: Callable[[int, VideoFrame, dict[str, Any], float], tuple[list[str], bool]],
    ) -> int:
        connector = self._connect_fn or ws_connect
        if connector is None:
            raise RuntimeError("未安装 websockets，请先运行: pip install websockets")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        if self.mode == "openai":
            headers["OpenAI-Beta"] = "realtime=v1"

        uri = self._ws_uri()
        t_conn = time.perf_counter()
        connect_kwargs: dict[str, Any] = {
            "additional_headers": headers,
            "proxy": None if self.direct else True,
            "open_timeout": min(15.0, self.timeout),
        }
        stop_event = asyncio.Event()
        shared: dict[str, Any] = {"last_sent": None, "prompt_at": time.perf_counter()}

        async with connector(uri, **connect_kwargs) as ws:
            conn_ms = (time.perf_counter() - t_conn) * 1000.0
            print(f"[ws] connected {self.model} ({self.mode}) in {conn_ms:.0f} ms")
            await ws.send(
                json.dumps(
                    {
                        "type": "session.update",
                        "session": {
                            "modalities": ["text"],
                            "instructions": build_system_prompt(
                                normalized=self.normalized_coords,
                                stream_ndjson=True,
                                has_uia=False,
                            ),
                        },
                    },
                    ensure_ascii=False,
                )
            )

            first = video.latest()
            await self._send_frame(ws, first, format_step_prompt(first, task, normalized=self.normalized_coords))
            shared["last_sent"] = first
            shared["prompt_at"] = time.perf_counter()
            await ws.send(json.dumps({"type": "response.create", "response": {"modalities": ["text"]}}))

            async def pusher() -> None:
                while not stop_event.is_set():
                    await asyncio.sleep(self.push_interval)
                    if stop_event.is_set():
                        break
                    try:
                        cur = video.latest(wait=0.2)
                    except TimeoutError:
                        continue
                    prev = shared["last_sent"]
                    if prev is None or frame_diff(prev, cur) >= self.min_diff:
                        await self._send_frame(ws, cur)
                        shared["last_sent"] = cur

            push_task = asyncio.create_task(pusher())
            parser = StreamingActionParser()
            step_index = 0
            turn_acted = False
            try:
                while step_index < steps:
                    remaining = self.timeout - (time.perf_counter() - shared["prompt_at"])
                    if remaining <= 0:
                        _safe_print(f"[ws] response timeout (>{self.timeout:.1f}s).")
                        break
                    try:
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=remaining)
                    except asyncio.TimeoutError:
                        _safe_print(f"[ws] response timeout (>{self.timeout:.1f}s).")
                        break
                    except Exception:
                        break
                    if isinstance(raw_msg, bytes):
                        raw_msg = raw_msg.decode("utf-8", errors="replace")
                    try:
                        ev = json.loads(raw_msg)
                    except json.JSONDecodeError:
                        continue
                    etype = ev.get("type", "")
                    if etype == "error":
                        raise RuntimeError(f"Realtime 服务端错误: {ev.get('error')}")
                    if etype in ("response.text.delta", "response.output_text.delta"):
                        delta = ev.get("delta") or ""
                        for action in parser.feed(delta):
                            ms = (time.perf_counter() - shared["prompt_at"]) * 1000.0
                            ref_frame = shared["last_sent"] or first
                            _, is_done = execute_decision(
                                step_index, ref_frame, {"say": parser.say, "actions": [action]}, ms
                            )
                            step_index += 1
                            turn_acted = True
                            if is_done or step_index >= steps:
                                return 0
                    elif etype == "response.done":
                        for action in parser.flush():
                            ms = (time.perf_counter() - shared["prompt_at"]) * 1000.0
                            ref_frame = shared["last_sent"] or first
                            _, is_done = execute_decision(
                                step_index, ref_frame, {"say": parser.say, "actions": [action]}, ms
                            )
                            step_index += 1
                            turn_acted = True
                            if is_done or step_index >= steps:
                                return 0
                        if not turn_acted:
                            if parser.say:
                                print(f"[ws] {parser.say}")
                            break
                        if step_index >= steps:
                            break
                        parser = StreamingActionParser()
                        turn_acted = False
                        nxt = video.latest(wait=1.0)
                        await self._send_frame(ws, nxt, "继续任务，输出下一批动作。")
                        shared["last_sent"] = nxt
                        shared["prompt_at"] = time.perf_counter()
                        await ws.send(json.dumps({"type": "response.create", "response": {"modalities": ["text"]}}))
            finally:
                stop_event.set()
                push_task.cancel()
                try:
                    await push_task
                except asyncio.CancelledError:
                    pass
        return 0


class DualBrainVision:
    """Runs the fast provider by default and escalates to a stronger planner on stalls or errors."""

    def __init__(self, fast: Any, planner: Any, *, stall_threshold: int = 2):
        self.fast = fast
        self.planner = planner
        self.stall_threshold = max(1, int(stall_threshold))
        self._stalls = 0
        self._active = fast
        self.last_model_ms = 0.0
        self.last_ttfa_ms = 0.0

    @property
    def model(self) -> str:
        return f"{self.fast.model} -> {self.planner.model}"

    @property
    def normalized_coords(self) -> bool:
        return bool(getattr(self._active, "normalized_coords", False))

    @property
    def ready(self) -> bool:
        return bool(self.fast.ready and self.planner.ready)

    @property
    def key_hint(self) -> str:
        if not self.fast.ready:
            return self.fast.key_hint
        return self.planner.key_hint

    def note_frame_change(self, changed: bool) -> None:
        self._stalls = 0 if changed else self._stalls + 1

    def decide(self, frame: VideoFrame, task: str, *, history: list[str] | None = None, uia_text: str = "") -> dict[str, Any]:
        return self.decide_stream(frame, task, history=history, uia_text=uia_text, on_action=None)

    def decide_stream(
        self,
        frame: VideoFrame,
        task: str,
        *,
        history: list[str] | None = None,
        uia_text: str = "",
        on_action: Callable[[dict[str, Any]], bool] | None = None,
    ) -> dict[str, Any]:
        use_planner = self._stalls >= self.stall_threshold
        chosen = self.planner if use_planner else self.fast
        self._active = chosen
        if use_planner:
            _safe_print(f"[dual] stalled {self._stalls} steps with no visible change; escalating to planner -> {self.planner.model}")
            self._stalls = 0
        try:
            res = chosen.decide_stream(frame, task, history=history, uia_text=uia_text, on_action=on_action)
        except Exception as exc:
            if chosen is self.fast:
                _safe_print(f"[dual] fast model error ({exc}); falling back to planner -> {self.planner.model}")
                self._active = self.planner
                res = self.planner.decide_stream(frame, task, history=history, uia_text=uia_text, on_action=on_action)
            else:
                raise
        self.last_model_ms = getattr(self._active, "last_model_ms", 0.0)
        self.last_ttfa_ms = getattr(self._active, "last_ttfa_ms", self.last_model_ms)
        return res

    def close(self) -> None:
        for child in (self.fast, self.planner):
            fn = getattr(child, "close", None)
            if callable(fn):
                fn()
