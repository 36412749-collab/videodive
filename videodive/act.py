"""Inject pointer and keyboard input on Windows with safety checks and kill switch."""

from __future__ import annotations

import ctypes
import math
import time
from ctypes import wintypes
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .capture import VideoFrame

user32 = ctypes.WinDLL("user32", use_last_error=True)

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
WHEEL_DELTA = 120

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
ULONG_PTR = ctypes.c_size_t

MAX_ACTIONS_PER_STEP = 60
MAX_TYPE_LEN = 2000
MAX_WAIT_MS = 10_000
MAX_SCROLL_DY = 50
VALID_BUTTONS = frozenset({"left", "right", "middle"})

_dpi_initialized = False


class UserAbortError(RuntimeError):
    """Raised when the human user moves the mouse and takes over control."""


class RiskyActionError(RuntimeError):
    """Raised when a destructive action is blocked in non-interactive mode."""


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT

VK: dict[str, int] = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "menu": 0x12,
    "pause": 0x13,
    "capslock": 0x14,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "printscreen": 0x2C,
    "insert": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "win": 0x5B,
    "lwin": 0x5B,
    "meta": 0x5B,
    "super": 0x5B,
    "rwin": 0x5C,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
}


def ensure_dpi_aware() -> None:
    """Explicitly opt into Per-Monitor DPI awareness so coordinates match DXGI pixels."""
    global _dpi_initialized
    if _dpi_initialized:
        return
    _dpi_initialized = True
    try:
        fn = user32.SetProcessDpiAwarenessContext
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = wintypes.BOOL
        if fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2):
            return
    except Exception:
        pass
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        return
    except Exception:
        pass
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass


def resolve_vk(token: str) -> int:
    key = token.strip().lower()
    if key in VK:
        return VK[key]
    if len(key) == 1 and ("a" <= key <= "z" or "0" <= key <= "9"):
        return ord(key.upper())
    raise ValueError(f"unsupported key {token!r}")


def parse_key_chord(name: str) -> list[int]:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"unsupported key {name!r}")
    parts = [p.strip() for p in name.split("+") if p.strip()]
    if not parts or len(parts) > 4:
        raise ValueError(f"unsupported key chord {name!r}")
    return [resolve_vk(p) for p in parts]


def cursor_pos() -> tuple[int, int]:
    ensure_dpi_aware()
    point = POINT()
    if not user32.GetCursorPos(ctypes.byref(point)):
        raise OSError("GetCursorPos failed")
    return int(point.x), int(point.y)


def _send(inputs: list[INPUT]) -> None:
    if not inputs:
        return
    array = (INPUT * len(inputs))(*inputs)
    sent = user32.SendInput(len(array), array, ctypes.sizeof(INPUT))
    if sent != len(array):
        err = ctypes.get_last_error()
        raise OSError(err or 1, f"SendInput failed ({sent}/{len(array)})")


def _virtual_screen() -> tuple[int, int, int, int]:
    ensure_dpi_aware()
    return (
        user32.GetSystemMetrics(SM_XVIRTUALSCREEN),
        user32.GetSystemMetrics(SM_YVIRTUALSCREEN),
        user32.GetSystemMetrics(SM_CXVIRTUALSCREEN),
        user32.GetSystemMetrics(SM_CYVIRTUALSCREEN),
    )


def move_to(x: int, y: int) -> None:
    left, top, width, height = _virtual_screen()
    if width <= 1 or height <= 1:
        raise OSError("virtual screen is empty")
    nx = max(0, min(65535, round((x - left) * 65535 / (width - 1))))
    ny = max(0, min(65535, round((y - top) * 65535 / (height - 1))))
    event = INPUT()
    event.type = INPUT_MOUSE
    event.mi = MOUSEINPUT(nx, ny, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, 0, 1)
    _send([event])


def smooth_move_to(
    x: int,
    y: int,
    *,
    duration_ms: int | None = None,
    abort_px: int = 35,
    start_pos: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Glide the cursor smoothly with cubic ease-out while honoring the user kill switch."""
    if duration_ms is not None and duration_ms <= 0:
        move_to(x, y)
        return x, y
    try:
        sx0, sy0 = start_pos if start_pos is not None else cursor_pos()
    except OSError:
        move_to(x, y)
        return x, y
    dist = math.hypot(x - sx0, y - sy0)
    if dist < 6:
        move_to(x, y)
        return x, y
    dur = int(duration_ms) if duration_ms is not None else max(100, min(260, int(90 + dist * 0.08)))
    steps = max(6, min(22, dur // 12))
    step_s = (dur / 1000.0) / steps
    tol = max(abort_px, 45) if abort_px > 0 else 0
    prev = (sx0, sy0)
    for i in range(1, steps + 1):
        if tol > 0:
            _check_user_abort(prev, tol)
        t = i / steps
        ease = 1.0 - (1.0 - t) ** 3
        ix = round(sx0 + (x - sx0) * ease) if i < steps else x
        iy = round(sy0 + (y - sy0) * ease) if i < steps else y
        move_to(ix, iy)
        prev = (ix, iy)
        if i < steps:
            time.sleep(step_s)
    return x, y


def _button_flags(button: str) -> tuple[int, int]:
    b = button.lower()
    if b == "left":
        return MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP
    if b == "right":
        return MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
    if b == "middle":
        return MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
    raise ValueError(f"unsupported mouse button {button!r}")


def click(button: str = "left") -> None:
    down, up = _button_flags(button)
    press = INPUT()
    press.type = INPUT_MOUSE
    press.mi = MOUSEINPUT(0, 0, 0, down, 0, 1)
    release = INPUT()
    release.type = INPUT_MOUSE
    release.mi = MOUSEINPUT(0, 0, 0, up, 0, 1)
    _send([press, release])


def double_click(button: str = "left") -> None:
    click(button)
    time.sleep(0.03)
    click(button)


def scroll(dy: int) -> None:
    if dy == 0:
        return
    event = INPUT()
    event.type = INPUT_MOUSE
    event.mi = MOUSEINPUT(0, 0, int(dy) * WHEEL_DELTA & 0xFFFFFFFF, MOUSEEVENTF_WHEEL, 0, 1)
    _send([event])


def key_tap(name: str) -> None:
    vks = parse_key_chord(name)
    inputs: list[INPUT] = []
    for vk in vks:
        down = INPUT()
        down.type = INPUT_KEYBOARD
        down.ki = KEYBDINPUT(vk, 0, 0, 0, 1)
        inputs.append(down)
    for vk in reversed(vks):
        up = INPUT()
        up.type = INPUT_KEYBOARD
        up.ki = KEYBDINPUT(vk, 0, KEYEVENTF_KEYUP, 0, 1)
        inputs.append(up)
    _send(inputs)


def type_text(text: str) -> None:
    if len(text) > MAX_TYPE_LEN:
        raise ValueError(f"text too long ({len(text)} > {MAX_TYPE_LEN})")
    encoded = text.encode("utf-16-le")
    inputs: list[INPUT] = []
    for i in range(0, len(encoded), 2):
        unit = int.from_bytes(encoded[i : i + 2], "little")
        down = INPUT()
        down.type = INPUT_KEYBOARD
        down.ki = KEYBDINPUT(0, unit, KEYEVENTF_UNICODE, 0, 1)
        up = INPUT()
        up.type = INPUT_KEYBOARD
        up.ki = KEYBDINPUT(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, 1)
        inputs.extend((down, up))
    _send(inputs)


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} cannot be bool")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name}: {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite")
    return num


def _normalize_scroll(value: Any) -> int:
    num = _finite_number(value, "dy")
    if num == 0:
        return 0
    steps = math.ceil(abs(num)) if abs(num) < 1 else round(abs(num))
    steps = min(MAX_SCROLL_DY, steps)
    return steps if num > 0 else -steps


def _check_user_abort(expected: tuple[int, int] | None, abort_px: int) -> None:
    if expected is None or abort_px <= 0:
        return
    current = cursor_pos()
    if max(abs(current[0] - expected[0]), abs(current[1] - expected[1])) > abort_px:
        raise UserAbortError(f"检测到人工移动鼠标（预期 {expected}，当前 {current}），已立即中止")


def _resolve_target(
    action: dict[str, Any],
    frame: VideoFrame,
    *,
    normalized: bool,
    ref_map: dict[int, tuple[int, int]] | None,
    label: str,
    required: bool,
) -> tuple[int, int] | None:
    if "ref" in action and action["ref"] is not None:
        raw_ref = action["ref"]
        if isinstance(raw_ref, bool):
            raise ValueError(f"{label} ref 不能是布尔值")
        try:
            ref_id = int(raw_ref)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} ref 无效: {raw_ref!r}") from exc
        if ref_map and ref_id in ref_map:
            return ref_map[ref_id]
        if "x" not in action or "y" not in action:
            raise ValueError(f"{label} 未知控件 ref={ref_id}")
    if "x" in action or "y" in action:
        if "x" not in action or "y" not in action:
            raise ValueError(f"{label} 坐标不完整")
        x = _finite_number(action["x"], "x")
        y = _finite_number(action["y"], "y")
        return frame.to_screen(x, y, clamp=True, normalized=normalized)
    if required:
        raise ValueError(f"{label} 缺少 x/y 或 ref")
    return None


def validate_action(
    action: Any,
    frame: VideoFrame,
    *,
    idx: int = 0,
    normalized: bool = False,
    ref_map: dict[int, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    if not isinstance(action, dict):
        raise ValueError(f"action[{idx}] 不是对象: {type(action).__name__}")
    op = str(action.get("op", "")).strip().lower()
    if op == "done":
        return {"op": "done"}
    if op == "move":
        pos = _resolve_target(action, frame, normalized=normalized, ref_map=ref_map, label=f"action[{idx}] move", required=True)
        assert pos is not None
        return {"op": "move", "sx": pos[0], "sy": pos[1]}
    if op in ("click", "double_click"):
        button = str(action.get("button", "left")).strip().lower()
        if button not in VALID_BUTTONS:
            raise ValueError(f"action[{idx}] 不支持的鼠标按键: {button!r}")
        item: dict[str, Any] = {"op": op, "button": button}
        pos = _resolve_target(action, frame, normalized=normalized, ref_map=ref_map, label=f"action[{idx}] {op}", required=False)
        if pos is not None:
            item["sx"], item["sy"] = pos
        return item
    if op == "type":
        text = action.get("text")
        if not isinstance(text, str):
            raise ValueError(f"action[{idx}] type.text 必须是字符串")
        if len(text) > MAX_TYPE_LEN:
            raise ValueError(f"action[{idx}] type.text 超长（{len(text)} > {MAX_TYPE_LEN}）")
        return {"op": "type", "text": text}
    if op == "key":
        key = action.get("key")
        parse_key_chord(key)
        return {"op": "key", "key": str(key).strip().lower()}
    if op == "scroll":
        dy = _normalize_scroll(action.get("dy", -1))
        item = {"op": "scroll", "dy": dy}
        pos = _resolve_target(action, frame, normalized=normalized, ref_map=ref_map, label=f"action[{idx}] scroll", required=False)
        if pos is not None:
            item["sx"], item["sy"] = pos
        return item
    if op == "wait":
        ms = int(round(_finite_number(action.get("ms", 200), "ms")))
        if ms < 0:
            raise ValueError(f"action[{idx}] wait.ms 不能为负数")
        return {"op": "wait", "ms": min(MAX_WAIT_MS, ms)}
    return {"op": "skip", "raw_op": op}


def is_risky_action(item: dict[str, Any], prev_op: str | None = None) -> str | None:
    """Return a human-readable warning string if an action is potentially destructive."""
    if item.get("op") != "key":
        return None
    key = str(item.get("key", "")).lower().replace(" ", "")
    parts = set(key.split("+"))
    if "delete" in parts or "del" in parts:
        return f"按键 {key} 可能删除文件或内容"
    if "alt" in parts and "f4" in parts:
        return "按键 alt+f4 将关闭当前窗口"
    if prev_op == "type" and key in ("enter", "return", "ctrl+enter", "control+enter"):
        return f"输入文本后紧跟 {key}（可能发送消息或提交表单）"
    return None


def validate_actions(
    actions: list[Any],
    frame: VideoFrame,
    *,
    normalized: bool = False,
    ref_map: dict[int, tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Validate and normalize a full batch before any live action runs."""
    if not isinstance(actions, list):
        raise ValueError("actions 必须是数组")
    if len(actions) > MAX_ACTIONS_PER_STEP:
        raise ValueError(f"单步动作过多（{len(actions)} > {MAX_ACTIONS_PER_STEP}）")
    result: list[dict[str, Any]] = []
    for idx, action in enumerate(actions):
        item = validate_action(action, frame, idx=idx, normalized=normalized, ref_map=ref_map)
        result.append(item)
        if item["op"] == "done":
            break
    return result


def _smart_wait(
    ms: int,
    wait_probe: Callable[[], bool] | None,
    *,
    settle_ms: int = 120,
    max_settle_ms: int = 250,
) -> str:
    if ms <= 0:
        return "wait 0"
    if wait_probe is None or ms <= 250:
        time.sleep(ms / 1000.0)
        return f"wait {ms}"
    t0 = time.monotonic()
    deadline = t0 + ms / 1000.0
    settle_s = max(0.0, settle_ms / 1000.0)
    max_settle_s = max(settle_s, max_settle_ms / 1000.0)
    first_change: float | None = None
    quiet_since: float | None = None
    # Give the OS a brief moment before polling for visual change.
    time.sleep(0.12)
    while True:
        now = time.monotonic()
        if now >= deadline:
            break
        try:
            changed = bool(wait_probe())
        except Exception:
            break
        if changed:
            if first_change is None:
                first_change = now
            quiet_since = None
        elif first_change is not None:
            if quiet_since is None:
                quiet_since = now
            if now - quiet_since >= settle_s:
                elapsed = int(round((now - t0) * 1000.0))
                return f"wait {elapsed} (early/{ms})"
        if first_change is not None and (now - first_change) >= max_settle_s:
            elapsed = int(round((now - t0) * 1000.0))
            return f"wait {elapsed} (early/{ms})"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.05, remaining))
    return f"wait {ms}"


def perform_one(
    item: dict[str, Any],
    *,
    live: bool,
    tracked: tuple[int, int] | None = None,
    abort_px: int = 35,
    prev_op: str | None = None,
    confirm_risky: bool = False,
    risky_mode: str | None = None,
    wait_probe: Callable[[], bool] | None = None,
    smooth: bool = False,
) -> tuple[str, tuple[int, int] | None]:
    """Execute (or dry-run) a single already-validated action dict."""
    op = item["op"]
    if op == "done":
        return "done", tracked
    if op == "skip":
        return f"skip {item['raw_op']}", tracked

    mode = risky_mode if risky_mode is not None else ("prompt" if confirm_risky else "allow")
    if live and mode in ("prompt", "block"):
        reason = is_risky_action(item, prev_op=prev_op)
        if reason:
            if mode == "block":
                raise RiskyActionError(reason)
            ans = input(f"[安全拦截] {reason}。确认继续？(y/N): ").strip().lower()
            if ans != "y":
                return f"blocked-risky {item.get('key', op)}", tracked

    if live:
        _check_user_abort(tracked, abort_px)

    def _move_cursor(tx: int, ty: int) -> tuple[int, int]:
        if smooth:
            return smooth_move_to(tx, ty, abort_px=abort_px, start_pos=tracked)
        move_to(tx, ty)
        return (tx, ty)

    if op == "move":
        sx, sy = item["sx"], item["sy"]
        if live:
            tracked = _move_cursor(sx, sy)
        return f"move {sx},{sy}", tracked
    if op in ("click", "double_click"):
        button = item["button"]
        if "sx" in item:
            sx, sy = item["sx"], item["sy"]
            if live:
                tracked = _move_cursor(sx, sy)
                time.sleep(0.008)
                _check_user_abort(tracked, abort_px)
                (double_click if op == "double_click" else click)(button)
            return f"{op} {button} {sx},{sy}", tracked
        if live:
            (double_click if op == "double_click" else click)(button)
        return f"{op} {button}", tracked
    if op == "type":
        text = item["text"]
        if live:
            type_text(text)
        return f"type ({len(text)} chars)", tracked
    if op == "key":
        key = item["key"]
        if live:
            key_tap(key)
        return f"key {key}", tracked
    if op == "scroll":
        dy = item["dy"]
        if "sx" in item:
            sx, sy = item["sx"], item["sy"]
            if live:
                tracked = _move_cursor(sx, sy)
                time.sleep(0.008)
                _check_user_abort(tracked, abort_px)
                scroll(dy)
            return f"scroll {dy} {sx},{sy}", tracked
        if live:
            scroll(dy)
        return f"scroll {dy}", tracked
    if op == "wait":
        ms = item["ms"]
        if live and ms > 0:
            return _smart_wait(ms, wait_probe), tracked
        return f"wait {ms}", tracked
    return f"skip {op}", tracked


def perform(
    actions: list[dict[str, Any]],
    frame: VideoFrame,
    live: bool,
    *,
    normalized: bool = False,
    ref_map: dict[int, tuple[int, int]] | None = None,
    expected_cursor: tuple[int, int] | None = None,
    abort_px: int = 35,
    step_delay_ms: int = 12,
    strict: bool | None = None,
    confirm_risky: bool = False,
    risky_mode: str | None = None,
    wait_probe: Callable[[], bool] | None = None,
    state: dict[str, Any] | None = None,
    smooth: bool = False,
) -> list[str]:
    """Validate and execute (or dry-run) an action batch.

    Returns human-readable log entries (with typed text redacted for safety).
    """
    is_strict = live if strict is None else strict
    normalized_actions = validate_actions(actions, frame, normalized=normalized, ref_map=ref_map)
    if is_strict:
        for item in normalized_actions:
            if item["op"] == "skip":
                raise ValueError(f"未知动作类型: {item['raw_op']!r}")

    log: list[str] = []
    tracked = expected_cursor
    if live and tracked is None and abort_px > 0:
        tracked = cursor_pos()

    prev_op: str | None = state.get("prev_op") if state else None
    for idx, item in enumerate(normalized_actions):
        entry, tracked = perform_one(
            item,
            live=live,
            tracked=tracked,
            abort_px=abort_px,
            prev_op=prev_op,
            confirm_risky=confirm_risky,
            risky_mode=risky_mode,
            wait_probe=wait_probe,
            smooth=smooth,
        )
        log.append(entry)
        prev_op = item["op"]
        if item["op"] == "done":
            break
        if live and step_delay_ms > 0 and idx + 1 < len(normalized_actions) and normalized_actions[idx + 1]["op"] != "done":
            time.sleep(step_delay_ms / 1000.0)

    if state is not None:
        if tracked is not None:
            state["cursor"] = tracked
        state["prev_op"] = prev_op
    return log


# Apply DPI awareness at import time so standalone callers match physical pixels.
ensure_dpi_aware()
