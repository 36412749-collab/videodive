"""Low-latency Gemini adapters: Interactions API (streaming + stateful) and Live API (WebSocket)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import time
from typing import Any, Callable

from .capture import VideoFrame, frame_diff
from .protocol import (
    StreamingActionParser,
    build_system_prompt,
    format_step_prompt,
    parse_decision,
)

try:
    from google import genai  # type: ignore
    from google.genai import types as genai_types  # type: ignore
except ImportError:  # pragma: no cover - optional until google-genai installed
    genai = None
    genai_types = None

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_LIVE_MODEL = "gemini-3.8-live"


def _safe_print(msg: str) -> None:
    """安全打印日志，防止非 UTF-8 控制台（如英文 Windows cp1252）抛出 UnicodeEncodeError。"""
    try:
        print(msg)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(msg.encode(enc, errors="replace").decode(enc, errors="replace"))

# Models verified not to accept THINKING_LEVEL_MINIMAL; auto-promote to "low".
_NO_MINIMAL_PREFIXES = ("gemini-3.8-", "gemini-4-")


def _decision_schema(*, normalized: bool = True) -> dict[str, Any]:
    coord_desc = "0..1000 归一化坐标（左上 0,0，右下 1000,1000）" if normalized else "输入画面像素坐标"
    x_prop: dict[str, Any] = {"type": "number", "description": f"横坐标，{coord_desc}"}
    y_prop: dict[str, Any] = {"type": "number", "description": f"纵坐标，{coord_desc}"}
    if normalized:
        x_prop["minimum"], x_prop["maximum"] = 0, 1000
        y_prop["minimum"], y_prop["maximum"] = 0, 1000
    return {
        "type": "object",
        "properties": {
            "say": {"type": "string"},
            "actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "op": {
                            "type": "string",
                            "enum": [
                                "move",
                                "click",
                                "double_click",
                                "type",
                                "key",
                                "scroll",
                                "wait",
                                "done",
                            ],
                        },
                        "ref": {"type": "integer", "description": "UIA 控件编号（若提供控件列表优先使用）"},
                        "x": x_prop,
                        "y": y_prop,
                        "button": {"type": "string", "enum": ["left", "right", "middle"]},
                        "text": {"type": "string"},
                        "key": {"type": "string"},
                        "dy": {"type": "number"},
                        "ms": {"type": "integer"},
                    },
                    "required": ["op"],
                },
            },
        },
        "required": ["say", "actions"],
    }


DECISION_SCHEMA = _decision_schema(normalized=True)


def _live_system_prompt(*, normalized: bool = True) -> str:
    coord_rule = (
        "坐标 x、y 必须使用 0 到 1000 的归一化整数（左上角 0,0，右下角 1000,1000），请尽量瞄准按钮或输入框中心。"
        if normalized
        else "坐标 x、y 是当前输入视频画面的像素，原点在左上角，请尽量瞄准按钮或输入框中心。"
    )
    return f"""你正在通过实时视频流观察 Windows 桌面并操控键鼠完成任务。
每当需要执行操作或汇报完成时，请立刻调用 `act_desktop` 工具，把简短说明放在 `say`，动作列表放在 `actions`。
可以一次在 `actions` 中批量提交多个连续且确定的动作（如 click -> type -> key），若某步会切换页面且未知新坐标，在该步后等待下一帧再调用。
{coord_rule}
若输入文本提供了控件列表，优先使用 `ref` 编号代替 x、y。
支持的 op：move、click（必须带 ref 或 x、y，除非刚 move 过）、double_click、type、key（支持组合键如 ctrl+c）、scroll（dy 正上负下）、wait（ms）、done。
安全红线（最高优先级）：不要发送消息、不要付款、不要输入密码、不要删除文件；不确定、拒绝或任务完成时，调用 act_desktop 且 actions 只放 done。
语音回复保持极简（一句话以内），把重点放在调用 `act_desktop`。"""


def _resolve_api_key(api_key: str | None) -> str | None:
    return api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def _require_genai() -> None:
    if genai is None or genai_types is None:
        raise RuntimeError("未安装 google-genai（需要 >= 3.5.0），请先运行: pip install -U google-genai")


def _media_resolution_enum(name: str) -> Any:
    mapping = {
        "low": genai_types.MediaResolution.MEDIA_RESOLUTION_LOW,
        "medium": genai_types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
        "high": genai_types.MediaResolution.MEDIA_RESOLUTION_HIGH,
    }
    return mapping.get(name.lower(), genai_types.MediaResolution.MEDIA_RESOLUTION_MEDIUM)


def effective_thinking_level(model: str, requested: str) -> str:
    tl = requested.strip().lower()
    if tl == "minimal" and any(model.startswith(prefix) for prefix in _NO_MINIMAL_PREFIXES):
        return "low"
    return tl


def build_live_act_tool(*, normalized: bool = True) -> Any:
    """Build the NON_BLOCKING act_desktop FunctionDeclaration for Gemini 3.8 Live."""
    _require_genai()
    coord_desc = "0..1000 归一化坐标" if normalized else "像素坐标"
    return genai_types.FunctionDeclaration(
        name="act_desktop",
        description="在 Windows 桌面上执行一批键鼠动作，或以 done 结束/汇报结果。",
        behavior="NON_BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "say": {"type": "STRING", "description": "简短说明当前判断或已执行意图"},
                "actions": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "op": {
                                "type": "STRING",
                                "description": "move|click|double_click|type|key|scroll|wait|done",
                            },
                            "ref": {"type": "INTEGER", "description": "UIA 控件编号"},
                            "x": {"type": "NUMBER", "description": coord_desc},
                            "y": {"type": "NUMBER", "description": coord_desc},
                            "button": {"type": "STRING"},
                            "text": {"type": "STRING"},
                            "key": {"type": "STRING"},
                            "dy": {"type": "NUMBER"},
                            "ms": {"type": "INTEGER"},
                        },
                        "required": ["op"],
                    },
                },
            },
            "required": ["say", "actions"],
        },
    )


def build_interaction_kwargs(
    *,
    model: str,
    frame: VideoFrame,
    prompt: str,
    resolution: str = "medium",
    thinking_level: str = "minimal",
    previous_interaction_id: str | None = None,
    store: bool = True,
    max_output_tokens: int | None = None,
    use_schema: bool = True,
    normalized: bool = True,
    stream_ndjson: bool = False,
    has_uia: bool = False,
) -> dict[str, Any]:
    """Build request kwargs for `client.interactions.create` (google-genai >= 3.5)."""
    res = resolution.lower() if resolution.lower() in ("low", "medium", "high", "ultra_high") else "medium"
    b64 = base64.b64encode(frame.jpeg).decode("ascii")
    tl = effective_thinking_level(model, thinking_level)
    if max_output_tokens is None:
        max_output_tokens = 512 if tl in ("minimal", "none") else 2048
    gen_cfg: dict[str, Any] = {
        "temperature": 0.0,
        "max_output_tokens": int(max_output_tokens),
    }
    if tl in ("minimal", "low", "medium", "high", "xhigh"):
        gen_cfg["thinking_level"] = tl

    kwargs: dict[str, Any] = {
        "model": model,
        "system_instruction": build_system_prompt(
            normalized=normalized,
            stream_ndjson=stream_ndjson,
            has_uia=has_uia,
        ),
        "input": [
            {"type": "image", "data": b64, "mime_type": "image/jpeg", "resolution": res},
            {"type": "text", "text": prompt},
        ],
        "generation_config": gen_cfg,
        "store": bool(store),
    }
    if stream_ndjson:
        kwargs["stream"] = True
        kwargs["response_format"] = {"type": "text", "mime_type": "text/plain"}
    elif use_schema:
        kwargs["response_format"] = {
            "type": "text",
            "mime_type": "application/json",
            "schema": _decision_schema(normalized=normalized),
        }
    else:
        kwargs["response_format"] = {"type": "text", "mime_type": "application/json"}
    if previous_interaction_id:
        kwargs["previous_interaction_id"] = previous_interaction_id
    return kwargs


class GeminiVision:
    """Fast stateful Gemini vision adapter over the official Interactions API.

    Supports both NDJSON stream-and-act (`decide_stream`) and schema-constrained JSON (`decide`).
    Defaults to 0..1000 normalized coordinates matching Gemini's native grounding space.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        *,
        thinking_level: str = "minimal",
        resolution: str = "medium",
        stateful: bool = True,
        max_history_turns: int = 8,
        timeout: float = 30.0,
        use_schema: bool = True,
        normalized_coords: bool = True,
        stream: bool = True,
        client: Any = None,
    ):
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.api_key = _resolve_api_key(api_key)
        self.thinking_level = thinking_level
        self.resolution = resolution
        self.stateful = stateful
        self.max_history_turns = max(1, int(max_history_turns))
        self.timeout = float(timeout)
        self.use_schema = use_schema
        self.normalized_coords = normalized_coords
        self.stream = stream
        self._client = client
        self._prev_id: str | None = None
        self._turn_count = 0
        self.last_model_ms = 0.0
        self.last_ttfa_ms = 0.0
        self.last_interaction_id: str | None = None

    @property
    def ready(self) -> bool:
        return bool(self.api_key or self._client is not None)

    @property
    def key_hint(self) -> str:
        return f"没有 GEMINI_API_KEY（或 GOOGLE_API_KEY），接不上 {self.model}"

    def _get_client(self) -> Any:
        if self._client is None:
            _require_genai()
            if not self.api_key:
                raise RuntimeError(self.key_hint)
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def reset(self) -> None:
        self._prev_id = None
        self._turn_count = 0

    def close(self) -> None:
        if self._client is not None:
            close_fn = getattr(self._client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            self._client = None

    def __enter__(self) -> GeminiVision:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _create_with_fallback(
        self,
        client: Any,
        kwargs: dict[str, Any],
        frame: VideoFrame,
        task: str,
        history: list[str] | None,
        uia_text: str,
    ) -> Any:
        prev_id = kwargs.get("previous_interaction_id")
        try:
            return client.interactions.create(timeout=self.timeout, **kwargs)
        except Exception as exc:
            msg = str(exc)
            if "THINKING_LEVEL_MINIMAL" in msg and kwargs["generation_config"].get("thinking_level") == "minimal":
                kwargs["generation_config"]["thinking_level"] = "low"
                kwargs["generation_config"]["max_output_tokens"] = max(
                    2048, int(kwargs["generation_config"].get("max_output_tokens", 0))
                )
                try:
                    return client.interactions.create(timeout=self.timeout, **kwargs)
                except Exception as retry_exc:
                    raise RuntimeError(f"Gemini 接口请求失败 ({self.model}): {retry_exc}") from retry_exc
            if prev_id is not None:
                self.reset()
                kwargs.pop("previous_interaction_id", None)
                kwargs["input"][1]["text"] = format_step_prompt(
                    frame, task, history=history, normalized=self.normalized_coords, uia_text=uia_text
                )
                try:
                    return client.interactions.create(timeout=self.timeout, **kwargs)
                except Exception as retry_exc:
                    raise RuntimeError(f"Gemini 接口请求失败 ({self.model}): {retry_exc}") from retry_exc
            raise RuntimeError(f"Gemini 接口请求失败 ({self.model}): {exc}") from exc

    def _record_chain(self, inter_id: str | None, used_prev: bool) -> None:
        self.last_interaction_id = inter_id
        if self.stateful and inter_id:
            self._turn_count = (self._turn_count + 1) if used_prev else 1
            self._prev_id = inter_id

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
        client = self._get_client()
        use_stream = self.stream and on_action is not None
        use_prev = self.stateful and self._prev_id is not None and self._turn_count < self.max_history_turns
        prev_id = self._prev_id if use_prev else None
        prompt = format_step_prompt(
            frame,
            task,
            history=None if use_prev else history,
            normalized=self.normalized_coords,
            uia_text=uia_text,
        )
        kwargs = build_interaction_kwargs(
            model=self.model,
            frame=frame,
            prompt=prompt,
            resolution=self.resolution,
            thinking_level=self.thinking_level,
            previous_interaction_id=prev_id,
            store=self.stateful,
            use_schema=self.use_schema,
            normalized=self.normalized_coords,
            stream_ndjson=use_stream,
            has_uia=bool(uia_text),
        )

        self.last_ttfa_ms = 0.0
        t0 = time.perf_counter()
        result = self._create_with_fallback(client, kwargs, frame, task, history, uia_text)
        used_prev = "previous_interaction_id" in kwargs

        if not use_stream:
            self.last_model_ms = (time.perf_counter() - t0) * 1000.0
            self.last_ttfa_ms = self.last_model_ms
            self._record_chain(getattr(result, "id", None), used_prev)
            return parse_decision(getattr(result, "output_text", None))

        parser = StreamingActionParser()
        stopped = False
        completed_id: str | None = None
        try:
            for event in result:
                etype = getattr(event, "event_type", "")
                if etype in ("step.delta", "content.delta"):
                    delta = getattr(event, "delta", None)
                    if delta is not None and getattr(delta, "type", None) == "text":
                        txt = getattr(delta, "text", None)
                        if isinstance(txt, str) and txt:
                            for action in parser.feed(txt):
                                if self.last_ttfa_ms == 0.0:
                                    self.last_ttfa_ms = (time.perf_counter() - t0) * 1000.0
                                if on_action is not None and on_action(action) is False:
                                    stopped = True
                                    break
                elif etype in ("interaction.created", "interaction.completed"):
                    inter = getattr(event, "interaction", None)
                    iid = getattr(inter, "id", None) if inter is not None else None
                    if iid:
                        completed_id = iid
                elif etype == "error":
                    raise RuntimeError(f"Gemini 流式错误 ({self.model}): {getattr(event, 'error', event)}")
                if stopped:
                    break
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Gemini 流式请求失败 ({self.model}): {exc}") from exc
        finally:
            close_fn = getattr(result, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        if not stopped:
            for action in parser.flush():
                if self.last_ttfa_ms == 0.0:
                    self.last_ttfa_ms = (time.perf_counter() - t0) * 1000.0
                if on_action is not None and on_action(action) is False:
                    break

        self.last_model_ms = (time.perf_counter() - t0) * 1000.0
        if self.last_ttfa_ms == 0.0:
            self.last_ttfa_ms = self.last_model_ms
        self._record_chain(completed_id, used_prev)
        say = parser.say if (parser.say or parser.actions) else parser.raw_text.strip()[:120]
        return {"say": say, "actions": parser.actions}


def build_live_config(
    *,
    model: str,
    resolution: str = "medium",
    thinking_level: str = "low",
    normalized: bool = True,
) -> Any:
    """Build LiveConnectConfig conforming to Gemini 3.8 Live protocol rules."""
    _require_genai()
    cfg_kwargs: dict[str, Any] = {
        "response_modalities": [genai_types.Modality.AUDIO],
        "output_audio_transcription": genai_types.AudioTranscriptionConfig(),
        "system_instruction": genai_types.Content(
            parts=[genai_types.Part(text=_live_system_prompt(normalized=normalized))]
        ),
        "tools": [genai_types.Tool(function_declarations=[build_live_act_tool(normalized=normalized)])],
        "media_resolution": _media_resolution_enum(resolution),
        "context_window_compression": genai_types.ContextWindowCompressionConfig(
            sliding_window=genai_types.SlidingWindow(),
        ),
    }
    if "extended-thinking" in model:
        tl = thinking_level.lower()
        if tl not in ("low", "medium", "high"):
            tl = "low"
        cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_level=tl)
    return genai_types.LiveConnectConfig(**cfg_kwargs)


def _normalize_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        parsed = json.loads(raw_args)
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"工具参数格式无效: {type(raw_args).__name__}")


class GeminiLiveRunner:
    """Bidirectional WebSocket desktop-control loop backed by Gemini 3.8 Live (v1beta)."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        *,
        resolution: str = "medium",
        thinking_level: str = "low",
        push_interval: float = 0.5,
        min_diff: float = 1.5,
        timeout: float = 30.0,
        normalized_coords: bool = True,
        api_version: str = "v1beta",
        client: Any = None,
    ):
        self.model = model or os.environ.get("GEMINI_LIVE_MODEL", DEFAULT_GEMINI_LIVE_MODEL)
        self.api_key = _resolve_api_key(api_key)
        self.resolution = resolution
        self.thinking_level = thinking_level
        self.push_interval = max(0.2, float(push_interval))
        self.min_diff = max(0.0, float(min_diff))
        self.timeout = max(3.0, float(timeout))
        self.normalized_coords = normalized_coords
        self.api_version = api_version
        self._client = client

    @property
    def ready(self) -> bool:
        return bool(self.api_key or self._client is not None)

    @property
    def key_hint(self) -> str:
        return f"没有 GEMINI_API_KEY（或 GOOGLE_API_KEY），接不上 {self.model}"

    def _get_client(self) -> Any:
        if self._client is None:
            _require_genai()
            if not self.api_key:
                raise RuntimeError(self.key_hint)
            self._client = genai.Client(
                api_key=self.api_key,
                http_options={"api_version": self.api_version},
            )
        return self._client

    def run(
        self,
        video: Any,
        task: str,
        *,
        steps: int,
        execute_decision: Callable[[int, VideoFrame, dict[str, Any], float], tuple[list[str], bool]],
    ) -> int:
        return asyncio.run(
            self._run_async(
                video=video,
                task=task,
                steps=steps,
                execute_decision=execute_decision,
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
        _require_genai()
        client = self._get_client()
        config = build_live_config(
            model=self.model,
            resolution=self.resolution,
            thinking_level=self.thinking_level,
            normalized=self.normalized_coords,
        )
        stop_event = asyncio.Event()
        shared: dict[str, Any] = {
            "last_sent": None,
            "last_prompt_at": time.perf_counter(),
        }

        async def send_frame(session: Any, frame: VideoFrame) -> None:
            await session.send_realtime_input(
                video=genai_types.Blob(data=frame.jpeg, mime_type="image/jpeg"),
            )
            shared["last_sent"] = frame

        async def video_pusher(session: Any) -> None:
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
                    await send_frame(session, cur)

        step_index = 0
        idle_turns_without_call = 0
        t_connect = time.perf_counter()
        async with client.aio.live.connect(model=self.model, config=config) as session:
            connect_ms = (time.perf_counter() - t_connect) * 1000.0
            print(f"[live] connected {self.model} ({self.api_version}) in {connect_ms:.0f} ms")
            first = video.latest()
            await send_frame(session, first)
            shared["last_prompt_at"] = time.perf_counter()
            await session.send_realtime_input(
                text=format_step_prompt(first, task, normalized=self.normalized_coords)
            )

            pusher = asyncio.create_task(video_pusher(session))
            transcript_buf: list[str] = []
            recv_iter = session.receive().__aiter__()
            try:
                while True:
                    remaining = self.timeout - (time.perf_counter() - shared["last_prompt_at"])
                    if remaining <= 0:
                        _safe_print(f"[live] action timeout (>{self.timeout:.1f}s).")
                        break
                    try:
                        message = await asyncio.wait_for(anext(recv_iter), timeout=remaining)
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError:
                        _safe_print(f"[live] action timeout (>{self.timeout:.1f}s).")
                        break

                    if getattr(message, "go_away", None):
                        _safe_print("[live] received server go_away; disconnecting.")
                        break

                    content = getattr(message, "server_content", None)
                    if content is not None:
                        out_tr = getattr(content, "output_transcription", None)
                        if out_tr and getattr(out_tr, "text", None):
                            transcript_buf.append(out_tr.text)

                    tool_call = getattr(message, "tool_call", None)
                    if tool_call and getattr(tool_call, "function_calls", None):
                        idle_turns_without_call = 0
                        responses = []
                        finished = False
                        for call in tool_call.function_calls:
                            if call.name != "act_desktop":
                                responses.append(
                                    genai_types.FunctionResponse(
                                        id=call.id,
                                        name=call.name,
                                        response={"error": f"unsupported tool {call.name}"},
                                    )
                                )
                                continue
                            model_ms = (time.perf_counter() - shared["last_prompt_at"]) * 1000.0
                            try:
                                args = _normalize_tool_args(call.args)
                                decision = parse_decision(json.dumps(args, ensure_ascii=False))
                                ref_frame = shared["last_sent"] or first
                                log, is_done = execute_decision(step_index, ref_frame, decision, model_ms)
                                step_index += 1
                                responses.append(
                                    genai_types.FunctionResponse(
                                        id=call.id,
                                        name=call.name,
                                        response={"ok": True, "log": log, "done": is_done},
                                    )
                                )
                                if is_done or step_index >= steps:
                                    finished = True
                                    break
                            except ValueError as exc:
                                _safe_print(f"[live] ignored invalid action: {exc}")
                                responses.append(
                                    genai_types.FunctionResponse(
                                        id=call.id,
                                        name=call.name,
                                        response={"ok": False, "error": str(exc)},
                                    )
                                )
                        if responses:
                            await session.send_tool_response(function_responses=responses)
                        if finished:
                            break
                        try:
                            after = video.latest(wait=0.5)
                            await send_frame(session, after)
                        except TimeoutError:
                            pass
                        shared["last_prompt_at"] = time.perf_counter()
                        continue

                    if content is not None and (
                        getattr(content, "turn_complete", False)
                        or getattr(content, "interaction_status", None) == "IDLE"
                    ):
                        if transcript_buf:
                            print("[live say]", "".join(transcript_buf).strip())
                            transcript_buf.clear()
                        idle_turns_without_call += 1
                        if idle_turns_without_call >= 2:
                            break
            finally:
                stop_event.set()
                pusher.cancel()
                try:
                    await pusher
                except asyncio.CancelledError:
                    pass
        return 0
