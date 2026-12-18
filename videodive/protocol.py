"""Unified action protocol, prompt builder, and streaming NDJSON/JSON parser."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .capture import VideoFrame

ACTION_OPS = ("move", "click", "double_click", "type", "key", "scroll", "wait", "done")


def build_system_prompt(
    *,
    normalized: bool = False,
    stream_ndjson: bool = False,
    has_uia: bool = False,
) -> str:
    coord_rule = (
        "坐标 x、y 使用 0 到 1000 的归一化整数（左上角 (0, 0)，右下角 (1000, 1000)），不要返回像素值；尽量瞄准按钮或输入框正中心。"
        if normalized
        else "坐标 x、y 是当前输入画面的像素，原点在左上角，尽量瞄准按钮或输入框正中心。"
    )
    uia_rule = (
        "\n如果下方提供了控件列表，优先直接用 `ref` 编号（例如 `{\"op\":\"click\",\"ref\":1}`），不要猜坐标；仅当目标不在控件列表内（如网页画布、图标、游戏）时才用 x、y。"
        if has_uia
        else ""
    )
    actions_doc = """支持的动作：
- {"op":"move","x":0,"y":0}（或 {"op":"move","ref":1}）
- {"op":"click","button":"left","x":0,"y":0}（推荐带 ref 或 x、y；除非刚 move 过，否则必须提供目标）
- {"op":"double_click","button":"left","x":0,"y":0}（或带 ref）
- {"op":"type","text":""}
- {"op":"key","key":"enter"}（支持组合键，如 ctrl+c、ctrl+v、alt+tab、ctrl+l）
- {"op":"scroll","dy":-3,"x":0,"y":0}（dy 正向上、负向下，x、y 或 ref 可选）
- {"op":"wait","ms":200}（0..10000）
- {"op":"done"}（任务完成、拒绝高危请求或需要人工接管时）"""

    if stream_ndjson:
        fmt_rule = (
            "输出格式（极速流式 NDJSON，每行一个独立 JSON 对象，严禁输出 Markdown 代码块、严禁包裹在 actions 数组中）：\n"
            "先直接输出动作行；结束时输出 {\"op\":\"done\",\"say\":\"简短一句话\"}（或未结束时在最后加 {\"op\":\"say\",\"text\":\"简短一句话\"}）。客户端收到第一行就会立刻执行鼠标键盘，请勿先写废话。\n"
            "可以连续输出多行确定的动作（如 click -> type -> key）；若某步会切换界面且未知新坐标，在该步后停止输出等待下一帧。"
        )
    else:
        fmt_rule = (
            "只返回 JSON，不要写任何解释或多余文字。格式：\n"
            "{\"say\":\"简短一句话\",\"actions\":[...]}\n"
            "可在一轮内批量返回多个连续且确定的动作（例如先 click 再 type 再 key），减少往返；若某步会导致界面切换且未知新坐标，在该步后结束本轮等待下一帧。"
        )

    return (
        "你正在实时观察 Windows 桌面最新画面并操控键鼠完成任务。\n"
        f"{fmt_rule}\n"
        f"{actions_doc}\n"
        f"{coord_rule}{uia_rule}\n"
        "安全红线（最高优先级，必须拒绝违反的任务并仅输出 done）：不要发送消息、不要付款、不要输入密码、不要删除文件；没有把握时不要点击，仅输出 done。"
    )


SYSTEM = build_system_prompt(normalized=False, stream_ndjson=False, has_uia=False)


def format_step_prompt(
    frame: VideoFrame,
    task: str,
    *,
    history: list[str] | None = None,
    normalized: bool = False,
    uia_text: str = "",
) -> str:
    parts: list[str] = []
    if normalized:
        parts.append("坐标系：0..1000 归一化坐标（左上 0,0，右下 1000,1000）。")
    else:
        parts.append(f"画面尺寸 {frame.image_width}x{frame.image_height}。")
    if history:
        parts.append("最近动作：" + "；".join(history[-3:]) + "。")
    if uia_text:
        parts.append("\n" + uia_text.strip() + "\n")
    parts.append(f"任务：{task}")
    return "".join(parts)


def coerce_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, str):
                chunks.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text", "output_text"):
                txt = part.get("text")
                if isinstance(txt, str):
                    chunks.append(txt)
        return "".join(chunks)
    if content is None:
        return ""
    raise ValueError(f"模型返回内容类型不支持: {type(content).__name__}")


def strip_code_fence(raw: str) -> str:
    text = raw.strip()
    if not text.startswith("```"):
        return text
    if "\n" in text:
        body = text.split("\n", 1)[1]
    else:
        body = text[3:]
        if body.lower().startswith("json") or body.lower().startswith("ndjson"):
            body = body.split("{", 1)[1] if "{" in body else ""
            if body:
                body = "{" + body
    if "```" in body:
        body = body.rsplit("```", 1)[0]
    return body.strip()


class StreamingActionParser:
    """Incrementally extracts action dicts from streamed NDJSON or wrapped JSON.

    Supports both:
    - NDJSON lines: `{"op":"click","x":1,"y":2}\n{"op":"done"}\n`
    - Legacy wrapped JSON: `{"say":"ok","actions":[{"op":"click",...},{"op":"done"}]}`
    """

    def __init__(self) -> None:
        self._buf: list[str] = []
        self._depth = 0
        self._in_str = False
        self._escape = False
        self._capturing = False
        self._say_parts: list[str] = []
        self.actions: list[dict[str, Any]] = []
        self.raw_text_parts: list[str] = []

    @property
    def say(self) -> str:
        return " ".join(p for p in self._say_parts if p).strip()

    @property
    def raw_text(self) -> str:
        return "".join(self.raw_text_parts)

    def _emit_object(self, obj: Any) -> list[dict[str, Any]]:
        if not isinstance(obj, dict):
            return []
        emitted: list[dict[str, Any]] = []
        op = obj.get("op")
        if isinstance(op, str) and op.strip():
            op_l = op.strip().lower()
            if op_l == "say":
                txt = obj.get("text") or obj.get("say") or ""
                if txt:
                    self._say_parts.append(str(txt).strip())
                return []
            if "say" in obj and obj["say"] and op_l == "done":
                self._say_parts.append(str(obj["say"]).strip())
            self.actions.append(obj)
            emitted.append(obj)
            return emitted

        # Wrapped JSON decision fallback: {"say": "...", "actions": [...]}
        if "say" in obj and obj["say"]:
            self._say_parts.append(str(obj["say"]).strip())
        if "actions" in obj and isinstance(obj["actions"], list):
            for item in obj["actions"]:
                if isinstance(item, dict):
                    emitted.extend(self._emit_object(item))
        return emitted

    def feed(self, chunk: str) -> list[dict[str, Any]]:
        if not chunk:
            return []
        self.raw_text_parts.append(chunk)
        emitted: list[dict[str, Any]] = []
        for ch in chunk:
            if not self._capturing:
                if ch == "{":
                    self._capturing = True
                    self._depth = 1
                    self._in_str = False
                    self._escape = False
                    self._buf = ["{"]
                continue

            self._buf.append(ch)
            if self._in_str:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_str = False
                continue

            if ch == '"':
                self._in_str = True
            elif ch == "{":
                self._depth += 1
            elif ch == "}":
                self._depth -= 1
                if self._depth == 0:
                    raw_obj = "".join(self._buf)
                    self._buf.clear()
                    self._capturing = False
                    try:
                        obj = json.loads(raw_obj)
                    except json.JSONDecodeError:
                        continue
                    emitted.extend(self._emit_object(obj))
        return emitted

    def flush(self) -> list[dict[str, Any]]:
        """Attempt best-effort recovery if the stream ended mid-object."""
        if not self._capturing or not self._buf:
            return []
        tail = "".join(self._buf).strip()
        self._buf.clear()
        self._capturing = False
        try:
            obj = json.loads(tail)
        except json.JSONDecodeError:
            return []
        return self._emit_object(obj)


def parse_decision(text: Any) -> dict[str, Any]:
    """Parse a full JSON decision object or NDJSON action stream into {say, actions}."""
    raw = strip_code_fence(coerce_text(text))
    if not raw:
        raise ValueError("模型返回为空")

    decoder = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    last_err: Exception | None = None
    pos = raw.find("{")
    while pos >= 0:
        try:
            obj, end = decoder.raw_decode(raw, pos)
            if isinstance(obj, dict):
                objs.append(obj)
                # If the first object looks like a wrapped decision (has "actions" or "say" without "op"), stop early
                # so trailing commentary containing `{note}` cannot interfere.
                if "op" not in obj and ("actions" in obj or "say" in obj or obj == {}):
                    break
            pos = raw.find("{", end)
        except json.JSONDecodeError as exc:
            last_err = exc
            pos = raw.find("{", pos + 1)

    if not objs:
        if last_err is not None:
            raise ValueError(f"模型返回 JSON 解析失败: {last_err}") from last_err
        raise ValueError(f"模型没有返回 JSON: {raw[:200]}")

    first = objs[0]
    if "op" not in first:
        if "actions" not in first or first["actions"] is None:
            actions: list[Any] = []
        elif isinstance(first["actions"], list):
            actions = first["actions"]
        else:
            raise ValueError("actions 不是数组")
        first["actions"] = actions
        say = first.get("say")
        first["say"] = "" if say is None else str(say)
        return first

    # NDJSON sequence of action dicts.
    say_parts: list[str] = []
    actions = []
    for item in objs:
        op = item.get("op")
        if isinstance(op, str) and op.strip().lower() == "say":
            txt = item.get("text") or item.get("say") or ""
            if txt:
                say_parts.append(str(txt).strip())
        elif "op" in item:
            if item.get("say") and str(op).strip().lower() == "done":
                say_parts.append(str(item["say"]).strip())
            actions.append(item)
        elif item.get("say"):
            say_parts.append(str(item["say"]).strip())
    return {"say": " ".join(say_parts).strip(), "actions": actions}
