"""Pure-stdlib Model Context Protocol (MCP) server for VideoDive (stdio + local HTTP)."""

from __future__ import annotations

import base64
import contextlib
import hmac
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import __version__
from .act import (
    MAX_ACTIONS_PER_STEP,
    RiskyActionError,
    UserAbortError,
    _virtual_screen,
    perform,
    validate_action,
)
from .capture import DesktopVideo, StaticFrameVideo, VideoFrame, frame_diff, load_image_frame, region_diff
from .config import detected_providers, load_dotenv
from .gemini import GeminiVision
from .overlay import ControlOverlay
from .providers import (
    PRESETS,
    AnthropicVision,
    OpenAICompatVision,
    resolve_api_key,
)
from .skills import Skill, SkillStore, compile_actions_with_ui, resolve_skill_step
from .uia import UISnapshot, capture_ui_snapshot
from .windows import focus_window, foreground_hwnd, list_windows, window_action

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
POINTER_OPS = frozenset({"move", "click", "double_click", "scroll"})
WINDOW_OPS = frozenset({"focus", "minimize", "maximize", "restore"})
_CHROME_ONLY_NAMES = frozenset({
    "minimize", "maximize", "restore", "close",
    "最小化", "最大化", "恢复", "还原", "关闭",
})


def _is_sparse_chrome_uia(ui: UISnapshot) -> bool:
    """True when UIA is empty or exposes only window title-bar buttons (e.g. Electron/CEF apps)."""
    if not ui.elements:
        return True
    if len(ui.elements) <= 4 and all(
        el.kind == "btn" and el.name.strip().lower() in _CHROME_ONLY_NAMES
        for el in ui.elements
    ):
        return True
    return False

SERVER_INSTRUCTIONS = (
    "VideoDive is a fast, live Windows computer-use server with smooth visible cursor movement and a click-through on-screen control indicator. "
    "ALWAYS minimize round-trips: chain up to 60 actions (including `focus`, `minimize`, `maximize`, `restore`, `move`, `click`, `type`, `key`, `scroll`, `wait`, `done`) "
    "into a SINGLE `desktop_act` call whenever the sequence is known, instead of calling one tool per window or per click. "
    "Pass a short `status` label so the user sees what you are doing, and set `release=true` (or include `{\"op\":\"done\"}`) on the final call to return control immediately. "
    "Call `desktop_see()` when you need fresh context: it returns foreground UIA controls with `ref` IDs (~19ms) and auto-attaches a JPEG when UIA is empty or chrome-only. "
    "You can also pass `observe='uia'`/`'both'` on `desktop_focus` and `observe_after='uia'`/`'both'` on `desktop_act` to combine act+verify in one call. "
    "Use `desktop_skills` to save/replay repeated workflows in ~50ms with zero tokens, or `desktop_do` to delegate a multi-step sub-task to a configured fast model."
)


def _action_item_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "op": {
                "type": "string",
                "enum": ["move", "click", "double_click", "type", "key", "scroll", "wait", "focus", "minimize", "maximize", "restore", "done"],
            },
            "ref": {"type": "integer", "description": "Exact UIA control ref returned by desktop_see."},
            "x": {"type": "number", "description": "X coordinate (0..1000 when coords='norm1000', or image pixels)."},
            "y": {"type": "number", "description": "Y coordinate (0..1000 when coords='norm1000', or image pixels)."},
            "button": {"type": "string", "enum": ["left", "right", "middle"]},
            "text": {"type": "string", "description": "Unicode text (supports Chinese & emoji via UTF-16)."},
            "key": {"type": "string", "description": "Key or chord, e.g. 'enter', 'ctrl+c', 'win+r', 'alt+tab'."},
            "dy": {"type": "number", "description": "Scroll wheel ticks (positive up, negative down)."},
            "ms": {"type": "integer", "description": "Wait in ms (0..10000); exits early after screen settles."},
            "hwnd": {"type": "integer", "description": "Window handle for focus/minimize/maximize/restore."},
            "title": {"type": "string", "description": "Case-insensitive window title substring for focus/minimize/maximize/restore."},
        },
        "required": ["op"],
    }


TOOLS: list[dict[str, Any]] = [
    {
        "name": "desktop_status",
        "description": "Inspect VideoDive MCP server status: live vs dry-run mode, risky-key guard, DXGI stream state, screen size, and ready LLM providers.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "desktop_windows",
        "description": "List visible top-level application windows (active window first) with hwnd, title, rect, and minimized flag. Filters out shell overlays, cloaked UWP hosts, and off-screen windows by default.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "default": 30, "minimum": 1, "maximum": 100},
                "include_system": {"type": "boolean", "default": False, "description": "Include OS shell/overlay/off-screen windows."},
            },
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "desktop_focus",
        "description": "Focus, minimize, maximize, or restore a visible window by exact hwnd or case-insensitive title substring. Optionally attach fresh UIA/image via `observe`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["focus", "minimize", "maximize", "restore"], "default": "focus"},
                "hwnd": {"type": "integer", "description": "Window handle from desktop_windows."},
                "title": {"type": "string", "description": "Case-insensitive window title substring."},
                "restore": {"type": "boolean", "default": True, "description": "Restore if minimized when action='focus'."},
                "observe": {"type": "string", "enum": ["none", "uia", "both"], "default": "none", "description": "Return fresh UIA or UIA+image right after the window action."},
                "release": {"type": "boolean", "default": False, "description": "Dismiss the on-screen control indicator after completing."},
            },
        },
        "annotations": {"readOnlyHint": False, "openWorldHint": False},
    },
    {
        "name": "desktop_see",
        "description": "Observe the desktop. Returns foreground UIA interactive controls with `ref` IDs (~19ms) and a `capture_id`. Automatically attaches a DXGI JPEG frame (~3ms hot) if UIA is empty or contains only window title-bar buttons (e.g. Electron), or set `include_image=true`/`false` explicitly.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_uia": {"type": "boolean", "default": True},
                "include_image": {
                    "type": "boolean",
                    "description": "Omit for auto (UIA only when rich controls exist; attach JPEG when UIA is empty or chrome-only). Set true to always attach a JPEG frame, or false for UIA only.",
                },
                "uia_max": {"type": "integer", "default": 45, "minimum": 1, "maximum": 150},
                "uia_timeout_ms": {"type": "integer", "default": 120, "minimum": 20, "maximum": 2000},
            },
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "desktop_act",
        "description": "Execute up to 60 live mouse, keyboard, and window actions (`focus`/`minimize`/`maximize`/`restore`, UIA `ref`, `norm1000`, `pixel`, chords, emoji, smart `wait`) in one call with smooth visible cursor movement, on-screen control indicator, mouse-move kill switch, and local stale-frame guard.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "items": _action_item_schema(),
                    "minItems": 1,
                    "maxItems": MAX_ACTIONS_PER_STEP,
                },
                "capture_id": {"type": "string", "description": "Optional capture_id from desktop_see; defaults to latest."},
                "coords": {"type": "string", "enum": ["norm1000", "pixel"], "default": "norm1000"},
                "instant": {"type": "boolean", "default": False, "description": "Teleport cursor immediately instead of smooth visible glide."},
                "status": {"type": "string", "description": "Short message shown in the top control indicator while executing."},
                "release": {"type": "boolean", "default": False, "description": "Return control and dismiss the on-screen indicator after finishing (also triggered by {\"op\":\"done\"})."},
                "allow_risky": {"type": "boolean", "default": False, "description": "Allow delete/alt+f4/type+enter when server is started with --guard-risky."},
                "smart_wait": {"type": "boolean", "default": True, "description": "Exit waits >250ms early after the screen changes and settles."},
                "check_stale": {"type": "boolean", "default": True, "description": "Skip pointer actions if the foreground window switched or pixels around the target changed significantly since capture."},
                "observe_after": {
                    "type": "string",
                    "enum": ["none", "uia", "both"],
                    "default": "none",
                    "description": "Return fresh UIA or UIA+image right after executing (1 round-trip act+verify).",
                },
                "dry_run": {"type": "boolean", "default": False, "description": "Preview actions without injecting real mouse/keyboard input."},
            },
            "required": ["actions"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
    },
    {
        "name": "desktop_skills",
        "description": "Manage semantic desktop Skills for ~50ms zero-token replay of repeated workflows (resolves controls by UIA name+kind, not brittle pixels).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "save", "run", "delete"]},
                "name": {"type": "string", "description": "Skill name (required for save/run/delete)."},
                "description": {"type": "string", "description": "Task description (used for save and auto-matching in desktop_do)."},
                "window_hint": {"type": "string", "description": "Optional window title to focus before running."},
                "steps": {
                    "type": "array",
                    "items": _action_item_schema(),
                    "description": "Action steps to save (transient `ref` IDs are auto-compiled to durable UIA name+kind anchors using capture_id).",
                },
                "capture_id": {"type": "string", "description": "Optional capture_id used to compile `ref` IDs during save."},
                "allow_risky": {"type": "boolean", "default": False},
                "dry_run": {"type": "boolean", "default": False},
            },
            "required": ["action"],
        },
        "annotations": {"readOnlyHint": False, "openWorldHint": False},
    },
    {
        "name": "desktop_do",
        "description": "Delegate a multi-step natural-language desktop task to a matching local Skill (~50ms, 0 tokens) or a fast streaming vision provider (e.g. deepseek, gemini, ollama).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Natural-language instruction to execute."},
                "provider": {"type": "string", "description": "Optional provider preset (e.g. deepseek, gemini, ollama, openai, claude, qwen). Defaults to first configured."},
                "model": {"type": "string", "description": "Optional model override."},
                "steps": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
                "use_uia": {"type": "boolean", "default": True},
                "use_skill_cache": {"type": "boolean", "default": True},
                "allow_risky": {"type": "boolean", "default": False},
                "dry_run": {"type": "boolean", "default": False},
                "timeout": {"type": "number", "default": 20.0},
            },
            "required": ["task"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": True},
    },
]


def _text_result(payload: Any, *, is_error: bool = False, extra_image: VideoFrame | None = None) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, indent=2)
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    if extra_image is not None and extra_image.jpeg:
        content.append(
            {
                "type": "image",
                "data": base64.b64encode(extra_image.jpeg).decode("ascii"),
                "mimeType": "image/jpeg",
            }
        )
    result: dict[str, Any] = {"content": content}
    if is_error:
        result["isError"] = True
    return result


def _current_desktop_name() -> str:
    try:
        import ctypes

        u = ctypes.WinDLL("user32", use_last_error=True)
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        hdesk = u.GetThreadDesktop(k.GetCurrentThreadId())
        buf = ctypes.create_unicode_buffer(256)
        u.GetUserObjectInformationW(hdesk, 2, buf, ctypes.sizeof(buf), ctypes.byref(ctypes.c_uint()))
        return buf.value
    except Exception:
        return "unknown"


class DesktopMCPService:
    """Stateful desktop service backing the MCP server with a hot DXGI video stream."""

    def __init__(
        self,
        *,
        live: bool = True,
        guard_risky: bool = False,
        smooth_mouse: bool = True,
        show_overlay: bool = True,
        frame_path: Path | None = None,
        screen_size: tuple[int, int] = (3440, 1440),
        max_edge: int = 1280,
        quality: int = 65,
        fps: int = 30,
        fast_resize: bool = False,
        abort_px: int = 35,
        stale_diff: float = 8.0,
        skills_dir: Path | None = None,
        video: Any = None,
    ):
        self.live_enabled = bool(live)
        self.guard_risky = bool(guard_risky)
        self.smooth_mouse = bool(smooth_mouse)
        self.frame_path = frame_path
        self.screen_size = screen_size
        self.max_edge = max_edge
        self.quality = quality
        self.fps = fps
        self.fast_resize = fast_resize
        self.abort_px = abort_px
        self.stale_diff = stale_diff
        self.skills = SkillStore(skills_dir)
        is_offline = frame_path is not None or isinstance(video, StaticFrameVideo)
        self.overlay = ControlOverlay(enabled=bool(show_overlay and not is_offline))
        self._video: Any = video
        self._video_started = False
        self._video_error: str | None = None
        self._lock = threading.RLock()
        self._captures: OrderedDict[str, tuple[VideoFrame | None, UISnapshot, float, int]] = OrderedDict()
        self._cap_seq = 0
        self._cursor_state: dict[str, Any] = {}
        self._adapters: dict[tuple[str, str | None], Any] = {}

    def _ensure_video(self) -> Any:
        if self._video is None:
            if self.frame_path is not None:
                frame = load_image_frame(
                    self.frame_path,
                    max_edge=self.max_edge,
                    jpeg_quality=self.quality,
                    screen_width=self.screen_size[0],
                    screen_height=self.screen_size[1],
                    fast=self.fast_resize,
                )
                self._video = StaticFrameVideo(frame)
            else:
                self._video = DesktopVideo(
                    fps=self.fps,
                    max_edge=self.max_edge,
                    jpeg_quality=self.quality,
                    fast_resize=self.fast_resize,
                )
        if not self._video_started:
            try:
                self._video.start()
                self._video_started = True
                self._video_error = None
            except Exception as exc:
                self._video_error = str(exc)
                self._video = None
                raise
        return self._video

    def _placeholder_frame(self) -> VideoFrame:
        try:
            left, top, width, height = _virtual_screen()
            if width <= 0 or height <= 0:
                left, top, width, height = 0, 0, self.screen_size[0], self.screen_size[1]
        except Exception:
            left, top, width, height = 0, 0, self.screen_size[0], self.screen_size[1]
        return VideoFrame(
            jpeg=b"",
            image_width=self.max_edge,
            image_height=max(1, round(self.max_edge * height / max(1, width))),
            screen_left=left,
            screen_top=top,
            screen_width=width,
            screen_height=height,
            captured_at=time.monotonic(),
        )

    def _record_capture(self, frame: VideoFrame | None, ui: UISnapshot) -> str:
        self._cap_seq += 1
        cid = f"c{self._cap_seq}"
        fg = 0 if (self.frame_path is not None or isinstance(self._video, StaticFrameVideo)) else foreground_hwnd()
        self._captures[cid] = (frame, ui, time.monotonic(), fg)
        while len(self._captures) > 10:
            self._captures.popitem(last=False)
        return cid

    def _get_capture(self, capture_id: str | None) -> tuple[VideoFrame | None, UISnapshot, int]:
        if capture_id:
            entry = self._captures.get(capture_id)
            if entry is None:
                raise ValueError(f"capture_id={capture_id!r} 不存在或已过期，请先调用 desktop_see")
            return entry[0], entry[1], entry[3]
        if self._captures:
            last = next(reversed(self._captures.values()))
            return last[0], last[1], last[3]
        return None, UISnapshot(), 0

    def _make_wait_probe(self, baseline: VideoFrame | None) -> Any:
        if baseline is None or not self._video_started or isinstance(self._video, StaticFrameVideo):
            return None
        ref = [baseline]

        def probe() -> bool:
            try:
                cur = self._video.latest(wait=0.02)
            except Exception:
                return False
            if frame_diff(ref[0], cur) >= 1.5:
                ref[0] = cur
                return True
            return False

        return probe

    def _pick_default_provider(self) -> str:
        ready = detected_providers()
        for preferred in ("deepseek", "gemini", "qwen", "openai", "claude", "grok", "openrouter"):
            if preferred in ready:
                return preferred
        for name in ready:
            if name != "custom":
                return name
        return "deepseek"

    def _get_adapter(self, provider: str | None, model: str | None, timeout: float) -> Any:
        pname = provider or self._pick_default_provider()
        if pname not in PRESETS:
            raise ValueError(f"不支持的 provider: {pname!r}")
        preset = PRESETS[pname]
        if preset.kind in ("gemini-live", "realtime-ws"):
            raise ValueError(f"desktop_do 暂不支持 WebSocket provider {pname!r}，请选用 HTTP/流式 provider（如 deepseek/gemini/ollama）")
        if preset.kind == "mock":
            from .cli import MockVision

            return MockVision()
        key_tuple = (pname, model)
        if key_tuple in self._adapters:
            return self._adapters[key_tuple]

        api_key = resolve_api_key(None, preset.env_key, preset.fallback_env)
        env_hint = preset.env_key or "API_KEY"
        resolved_model = model or preset.model
        if preset.kind == "gemini":
            adapter: Any = GeminiVision(
                model=model,
                api_key=api_key,
                timeout=timeout,
                normalized_coords=preset.normalized_coords,
                stream=True,
                stateful=False,
            )
        elif preset.kind == "anthropic":
            adapter = AnthropicVision(
                model=resolved_model,
                base_url=preset.base_url,
                api_key=api_key,
                env_hint=env_hint,
                timeout=timeout,
                normalized_coords=preset.normalized_coords,
                direct=preset.direct,
                stream=True,
            )
        elif preset.kind == "openai":
            adapter = OpenAICompatVision(
                model=resolved_model,
                base_url=preset.base_url,
                api_key=api_key,
                env_hint=env_hint,
                requires_key=preset.requires_key,
                timeout=timeout,
                detail="high",
                normalized_coords=preset.normalized_coords,
                direct=preset.direct,
                stream=True,
            )
        else:
            raise ValueError(f"不支持的 provider kind: {preset.kind!r}")
        if not adapter.ready:
            raise RuntimeError(adapter.key_hint)
        self._adapters[key_tuple] = adapter
        return adapter

    def close(self) -> None:
        with self._lock:
            for adapter in self._adapters.values():
                fn = getattr(adapter, "close", None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
            self._adapters.clear()
            self.overlay.close()
            if self._video is not None and self._video_started:
                try:
                    self._video.stop()
                except Exception:
                    pass
                self._video_started = False

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        with self._lock:
            # Never allow stray prints inside tools to corrupt MCP stdio JSON-RPC framing.
            with contextlib.redirect_stdout(sys.stderr):
                try:
                    if name == "desktop_status":
                        return self._tool_status()
                    if name == "desktop_windows":
                        return self._tool_windows(args)
                    if name == "desktop_focus":
                        return self._tool_focus(args)
                    if name == "desktop_see":
                        return self._tool_see(args)
                    if name == "desktop_act":
                        return self._tool_act(args)
                    if name == "desktop_skills":
                        return self._tool_skills(args)
                    if name == "desktop_do":
                        return self._tool_do(args)
                    return _text_result({"error": f"未知工具: {name}"}, is_error=True)
                except UserAbortError as exc:
                    self.overlay.show("aborted", "您已移动鼠标", duration_s=1.8)
                    return _text_result({"ok": False, "aborted_by_user": True, "error": str(exc)}, is_error=True)
                except Exception as exc:
                    if self.overlay.active:
                        self.overlay.hide()
                    return _text_result({"ok": False, "error": str(exc)}, is_error=True)

    def _tool_status(self) -> dict[str, Any]:
        desktop = _current_desktop_name()
        isolated = desktop.lower().startswith("exebox")
        screen = None
        try:
            screen = list(_virtual_screen())
        except Exception:
            pass
        data: dict[str, Any] = {
            "version": __version__,
            "mode": "live" if self.live_enabled else "dry_run_only",
            "guard_risky": self.guard_risky,
            "smooth_mouse": self.smooth_mouse,
            "overlay_enabled": self.overlay.enabled,
            "desktop": desktop,
            "isolated_desktop": isolated,
            "virtual_screen": screen,
            "video_started": self._video_started,
            "video_encoder": getattr(self._video, "encoder_name", "static" if self.frame_path else None),
            "video_error": self._video_error,
            "latest_capture_id": next(reversed(self._captures)) if self._captures else None,
            "saved_skills": len(self.skills.list()),
            "ready_providers": detected_providers(),
            "default_provider": self._pick_default_provider(),
        }
        if isolated and self.frame_path is None:
            data["hint"] = (
                "当前 MCP 进程运行在隔离桌面下，Windows DXGI 无法抓取主桌面。"
                "如需操控真实桌面，请在正常桌面终端运行 `videodive-mcp --http` 并通过 HTTP URL 连接。"
            )
        return _text_result(data)

    def _tool_windows(self, args: dict[str, Any]) -> dict[str, Any]:
        limit = int(args.get("limit", 30))
        include_system = bool(args.get("include_system", False))
        wins = [w.to_dict() for w in list_windows(limit=limit, include_system=include_system)]
        return _text_result({"count": len(wins), "windows": wins})

    def _tool_focus(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self.live_enabled:
            return _text_result(
                {"ok": False, "dry_run": True, "error": "服务端当前以 --dry-run 只读模式启动，去掉 --dry-run 后即可操作窗口。"},
                is_error=True,
            )
        action = str(args.get("action", "focus")).strip().lower()
        hwnd = args.get("hwnd")
        title = args.get("title")
        restore = bool(args.get("restore", True))
        observe = str(args.get("observe", "none")).strip().lower()
        release = bool(args.get("release", False))
        label = str(title) if title else f"hwnd={hwnd}"
        self.overlay.show("acting", f"{action} {label}", duration_s=30.0)
        win = window_action(
            action,
            hwnd=int(hwnd) if hwnd is not None else None,
            title=str(title) if title is not None else None,
            restore=restore,
        )
        ok = bool(win.active) if action == "focus" else (bool(win.minimized) if action == "minimize" else True)
        payload: dict[str, Any] = {"ok": ok, "action": action, "window": win.to_dict()}
        if not ok and action == "focus":
            payload["hint"] = "窗口未成功切到前台（可能受 Windows 前台锁或管理员权限限制），可改用 desktop_act 点击任务栏图标。"
        img: VideoFrame | None = None
        if observe in ("uia", "both"):
            _, after_meta, img = self._observe(include_uia=True, include_image=(observe == "both"))
            payload["after"] = after_meta
        if release:
            self.overlay.hide(notice="已交还控制权", notice_s=1.2)
        else:
            self.overlay.show("thinking", "", duration_s=45.0)
        return _text_result(payload, extra_image=img)

    def _observe(
        self,
        *,
        include_uia: bool,
        include_image: bool | None,
        uia_max: int = 45,
        uia_timeout_ms: int = 120,
    ) -> tuple[str, dict[str, Any], VideoFrame | None]:
        ui = capture_ui_snapshot(max_elements=uia_max, timeout_ms=uia_timeout_ms) if include_uia else UISnapshot()
        auto_image = include_image is None and _is_sparse_chrome_uia(ui)
        want_image = (include_image is True) or auto_image
        strict_image = include_image is True
        frame: VideoFrame | None = None
        cap_ms = 0.0
        video_err = None
        if want_image or self._video_started or self.frame_path is not None:
            t0 = time.perf_counter()
            try:
                video = self._ensure_video()
                frame = video.latest(wait=2.0)
                cap_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as exc:
                video_err = str(exc)
                if strict_image:
                    raise
        cid = self._record_capture(frame, ui)
        meta: dict[str, Any] = {
            "capture_id": cid,
            "mode": "live" if self.live_enabled else "dry_run_only",
            "window_title": ui.window_title,
            "uia_ms": round(ui.elapsed_ms, 1),
            "uia_count": len(ui.elements),
            "controls": [
                {"ref": el.ref, "kind": el.kind, "name": el.name}
                for el in ui.elements
            ],
        }
        if frame is not None:
            meta["screen"] = [frame.screen_width, frame.screen_height]
            meta["image"] = [frame.image_width, frame.image_height]
            meta["capture_ms"] = round(cap_ms, 1)
            meta["encode_ms"] = round(frame.encode_ms, 2)
            meta["jpeg_bytes"] = len(frame.jpeg)
        elif video_err:
            meta["video_warning"] = video_err
        return cid, meta, (frame if want_image else None)

    def _tool_see(self, args: dict[str, Any]) -> dict[str, Any]:
        include_uia = bool(args.get("include_uia", True))
        raw_img = args.get("include_image")
        include_image = None if raw_img is None else bool(raw_img)
        uia_max = int(args.get("uia_max", 45))
        uia_timeout_ms = int(args.get("uia_timeout_ms", 120))
        _, meta, img = self._observe(
            include_uia=include_uia,
            include_image=include_image,
            uia_max=uia_max,
            uia_timeout_ms=uia_timeout_ms,
        )
        if self.overlay.active:
            self.overlay.show("thinking", "", duration_s=45.0)
        return _text_result(meta, extra_image=img)

    def _tool_act(self, args: dict[str, Any]) -> dict[str, Any]:
        actions = args.get("actions")
        if not isinstance(actions, list) or not actions:
            return _text_result({"ok": False, "error": "actions 必须是非空数组"}, is_error=True)
        if len(actions) > MAX_ACTIONS_PER_STEP:
            return _text_result({"ok": False, "error": f"单批动作过多（{len(actions)} > {MAX_ACTIONS_PER_STEP}）"}, is_error=True)
        capture_id = args.get("capture_id")
        coords = str(args.get("coords", "norm1000")).lower()
        normalized = coords == "norm1000"
        allow_risky = bool(args.get("allow_risky", False))
        smart_wait = bool(args.get("smart_wait", True))
        check_stale = bool(args.get("check_stale", True))
        use_smooth = self.smooth_mouse and (not bool(args.get("instant", False)))
        status_text = str(args.get("status") or "").strip()
        release = bool(args.get("release", False))
        observe_after = str(args.get("observe_after", "none")).lower()
        force_dry = bool(args.get("dry_run", False))
        run_live = self.live_enabled and (not force_dry)

        ref_frame, ui, ref_fg = self._get_capture(str(capture_id) if capture_id else None)
        if ref_frame is None:
            ref_frame = self._placeholder_frame()

        # Stale-frame protection before pointer actions preceding the first window switch.
        pre_window_pointers: list[dict[str, Any]] = []
        for a in actions:
            if not isinstance(a, dict):
                continue
            op_name = str(a.get("op", "")).lower()
            if op_name in WINDOW_OPS:
                break
            if op_name in POINTER_OPS:
                pre_window_pointers.append(a)
        is_offline = self.frame_path is not None or isinstance(self._video, StaticFrameVideo)
        if run_live and check_stale and pre_window_pointers and not is_offline:
            cur_fg = foreground_hwnd()
            if ref_fg and cur_fg and cur_fg != ref_fg:
                if self.overlay.active:
                    self.overlay.show("thinking", "检测到窗口切换", duration_s=30.0)
                return _text_result(
                    {
                        "ok": False,
                        "stale_frame_skipped": True,
                        "reason": "foreground_changed",
                        "hint": "前台窗口已切换，已跳过旧画面操作；请重新调用 desktop_see。",
                    }
                )
            if self.stale_diff > 0 and ref_frame.jpeg and self._video_started:
                try:
                    now_frame = self._video.latest(wait=0.1)
                    target_xy: tuple[int, int] | None = None
                    try:
                        parsed = validate_action(pre_window_pointers[0], ref_frame, normalized=normalized, ref_map=ui.ref_map)
                        if "sx" in parsed and "sy" in parsed:
                            target_xy = (int(parsed["sx"]), int(parsed["sy"]))
                    except ValueError:
                        target_xy = None
                    if target_xy is not None:
                        drift = region_diff(ref_frame, now_frame, target_xy[0], target_xy[1])
                        scope = "local"
                    else:
                        drift = frame_diff(ref_frame, now_frame)
                        scope = "full"
                    if drift >= self.stale_diff:
                        return _text_result(
                            {
                                "ok": False,
                                "stale_frame_skipped": True,
                                "scope": scope,
                                "diff": round(drift, 2),
                                "hint": "目标区域画面已发生较大变化，已跳过旧坐标操作；请重新调用 desktop_see，或在动态画面上显式传 check_stale=false。",
                            }
                        )
                except Exception:
                    pass

        if run_live:
            self.overlay.show("acting", status_text or f"执行 {len(actions)} 个动作", duration_s=60.0)

        wait_probe = self._make_wait_probe(ref_frame if ref_frame.jpeg else None) if (run_live and smart_wait) else None
        # Reset expected cursor tracking at the start of a fresh MCP turn so manual mouse movement
        # between two separate user turns does not trigger a false abort.
        turn_state: dict[str, Any] = {"prev_op": self._cursor_state.get("prev_op")}
        log: list[str] = []
        pending: list[dict[str, Any]] = []
        hit_done = False

        def flush_pending() -> None:
            nonlocal hit_done
            if not pending:
                return
            seg_log = perform(
                pending,
                ref_frame,
                live=run_live,
                normalized=normalized,
                ref_map=ui.ref_map,
                expected_cursor=turn_state.get("cursor"),
                abort_px=self.abort_px,
                step_delay_ms=10,
                risky_mode="allow" if (not self.guard_risky or allow_risky) else "block",
                wait_probe=wait_probe,
                state=turn_state,
                smooth=use_smooth,
            )
            log.extend(seg_log)
            if "done" in seg_log:
                hit_done = True
            pending.clear()

        t0 = time.perf_counter()
        try:
            for item in actions:
                op_name = str(item.get("op", "")).strip().lower() if isinstance(item, dict) else ""
                if op_name in WINDOW_OPS:
                    flush_pending()
                    if hit_done:
                        break
                    hwnd_val = item.get("hwnd")
                    title_val = item.get("title")
                    desc = str(title_val) if title_val else f"hwnd={hwnd_val}"
                    if run_live:
                        if self.abort_px > 0 and turn_state.get("cursor") is not None:
                            from .act import _check_user_abort

                            _check_user_abort(turn_state.get("cursor"), self.abort_px)
                        if not status_text:
                            self.overlay.show("acting", f"{op_name} {desc}", duration_s=60.0)
                        w = window_action(
                            op_name,
                            hwnd=int(hwnd_val) if hwnd_val is not None else None,
                            title=str(title_val) if title_val is not None else None,
                            restore=bool(item.get("restore", True)),
                        )
                        log.append(f"{op_name} {w.title!r}")
                        if smart_wait and self._video_started and not is_offline:
                            try:
                                wait_probe = self._make_wait_probe(self._video.latest(wait=0.05))
                            except Exception:
                                pass
                    else:
                        log.append(f"{op_name} {desc}")
                    turn_state["prev_op"] = op_name
                else:
                    pending.append(item)
            if not hit_done:
                flush_pending()
        except RiskyActionError as exc:
            if run_live:
                self.overlay.show("thinking", "等待确认高危动作", duration_s=30.0)
            return _text_result(
                {
                    "ok": False,
                    "blocked_risky": True,
                    "reason": str(exc),
                    "executed": log,
                    "hint": "命中高危动作拦截。请向用户确认后重试并传入 allow_risky=true。",
                }
            )
        act_ms = (time.perf_counter() - t0) * 1000.0
        self._cursor_state["prev_op"] = turn_state.get("prev_op")

        resp: dict[str, Any] = {
            "ok": True,
            "live": run_live,
            "act_ms": round(act_ms, 1),
            "log": log,
        }
        if not self.live_enabled and not force_dry:
            resp["note"] = "服务端当前以 --dry-run 只读模式启动，本次仅预演；去掉 --dry-run 即可真实操控。"

        img: VideoFrame | None = None
        if observe_after in ("uia", "both"):
            _, after_meta, img = self._observe(
                include_uia=True,
                include_image=(observe_after == "both"),
            )
            resp["after"] = after_meta
        if run_live:
            if release or hit_done:
                self.overlay.hide(notice="已交还控制权", notice_s=1.2)
            else:
                self.overlay.show("thinking", "", duration_s=45.0)
        return _text_result(resp, extra_image=img)

    def _run_skill(self, skill: Skill, *, run_live: bool, allow_risky: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        if skill.window_hint and run_live:
            try:
                focus_window(title=skill.window_hint, restore=True)
                time.sleep(0.05)
            except LookupError:
                pass
        ui = capture_ui_snapshot() if any("ui_name" in s for s in skill.steps) else UISnapshot()
        resolved = [resolve_skill_step(step, ui) for step in skill.steps]
        frame = self._video.latest(wait=0.2) if (self._video_started and self._video is not None) else self._placeholder_frame()
        wait_probe = self._make_wait_probe(frame if frame.jpeg else None) if run_live else None
        turn_state: dict[str, Any] = {}
        log = perform(
            resolved,
            frame,
            live=run_live,
            normalized=True,
            ref_map=ui.ref_map,
            abort_px=self.abort_px,
            step_delay_ms=10,
            risky_mode="allow" if (not self.guard_risky or allow_risky) else "block",
            wait_probe=wait_probe,
            state=turn_state,
            smooth=self.smooth_mouse,
        )
        skill.runs += 1
        self.skills.save(skill)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "skill": skill.name,
            "live": run_live,
            "elapsed_ms": round(elapsed_ms, 1),
            "log": log,
        }

    def _tool_skills(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "")).lower()
        if action == "list":
            items = [s.to_summary() for s in self.skills.list()]
            return _text_result({"count": len(items), "skills": items})
        name = str(args.get("name", "")).strip()
        if not name:
            return _text_result({"ok": False, "error": "缺少 name 参数"}, is_error=True)
        if action == "delete":
            deleted = self.skills.delete(name)
            return _text_result({"ok": deleted, "name": name})
        if action == "save":
            steps = args.get("steps")
            if not isinstance(steps, list) or not steps:
                return _text_result({"ok": False, "error": "save 需要非空 steps 数组"}, is_error=True)
            _, ui, _ = self._get_capture(args.get("capture_id"))
            compiled = compile_actions_with_ui(steps, ui)
            skill = Skill(
                name=name,
                description=str(args.get("description", "")),
                window_hint=str(args.get("window_hint", "")),
                steps=compiled,
            )
            path = self.skills.save(skill)
            return _text_result({"ok": True, "saved": str(path), "skill": skill.to_summary()})
        if action == "run":
            skill = self.skills.get(name)
            if skill is None:
                return _text_result({"ok": False, "error": f"未找到技能 {name!r}"}, is_error=True)
            run_live = self.live_enabled and (not bool(args.get("dry_run", False)))
            allow_risky = bool(args.get("allow_risky", False))
            try:
                return _text_result(self._run_skill(skill, run_live=run_live, allow_risky=allow_risky))
            except RiskyActionError as exc:
                return _text_result({"ok": False, "blocked_risky": True, "reason": str(exc)})
            except LookupError as exc:
                return _text_result({"ok": False, "fallback_needed": True, "error": str(exc)})
        return _text_result({"ok": False, "error": f"未知 action: {action!r}"}, is_error=True)

    def _tool_do(self, args: dict[str, Any]) -> dict[str, Any]:
        task = str(args.get("task", "")).strip()
        if not task:
            return _text_result({"ok": False, "error": "task 不能为空"}, is_error=True)
        run_live = self.live_enabled and (not bool(args.get("dry_run", False)))
        allow_risky = bool(args.get("allow_risky", False))
        use_skill_cache = bool(args.get("use_skill_cache", True))

        if use_skill_cache:
            matched = self.skills.match_task(task)
            if matched is not None:
                try:
                    res = self._run_skill(matched, run_live=run_live, allow_risky=allow_risky)
                    res["source"] = "skill_cache"
                    return _text_result(res)
                except LookupError:
                    # Semantic anchor missing; transparently fall back to the fast vision model.
                    pass
                except RiskyActionError as exc:
                    return _text_result({"ok": False, "blocked_risky": True, "reason": str(exc)})

        steps = max(1, min(20, int(args.get("steps", 5))))
        use_uia = bool(args.get("use_uia", True))
        timeout = float(args.get("timeout", 20.0))
        adapter = self._get_adapter(args.get("provider"), args.get("model"), timeout)
        video = self._ensure_video()

        history: list[str] = []
        trace: list[dict[str, Any]] = []
        t_all = time.perf_counter()
        done = False
        if run_live:
            self.overlay.show("acting", task, duration_s=120.0)
        for idx in range(steps):
            frame = video.latest(wait=2.0)
            ui = capture_ui_snapshot() if use_uia else UISnapshot()
            uia_text = ui.format_text()
            step_log: list[str] = []
            act_ms_total = 0.0
            turn_state: dict[str, Any] = {}
            wait_probe = self._make_wait_probe(frame) if run_live else None

            from .act import MAX_ACTIONS_PER_STEP, perform_one

            def on_action(raw_act: dict[str, Any]) -> bool:
                nonlocal act_ms_total, done
                if len(step_log) >= MAX_ACTIONS_PER_STEP:
                    return False
                try:
                    item = validate_action(
                        raw_act,
                        frame,
                        idx=len(step_log),
                        normalized=bool(getattr(adapter, "normalized_coords", False)),
                        ref_map=ui.ref_map,
                    )
                except ValueError as exc:
                    step_log.append(f"invalid({exc})")
                    return True
                if item["op"] == "skip":
                    step_log.append(f"skip {item['raw_op']}")
                    return not run_live
                ta = time.perf_counter()
                try:
                    entry, new_tracked = perform_one(
                        item,
                        live=run_live,
                        tracked=turn_state.get("cursor"),
                        abort_px=self.abort_px,
                        prev_op=turn_state.get("prev_op"),
                        risky_mode="allow" if (not self.guard_risky or allow_risky) else "block",
                        wait_probe=wait_probe,
                        smooth=self.smooth_mouse,
                    )
                except RiskyActionError as exc:
                    step_log.append(f"blocked-risky({exc})")
                    return False
                act_ms_total += (time.perf_counter() - ta) * 1000.0
                if new_tracked is not None:
                    turn_state["cursor"] = new_tracked
                turn_state["prev_op"] = item["op"]
                step_log.append(entry)
                if item["op"] == "done":
                    done = True
                    return False
                return True

            if run_live and self.abort_px > 0:
                from .act import cursor_pos

                turn_state["cursor"] = cursor_pos()

            decision = adapter.decide_stream(frame, task, history=history, uia_text=uia_text, on_action=on_action)
            net_model_ms = max(0.0, float(getattr(adapter, "last_model_ms", 0.0)) - act_ms_total)
            trace.append(
                {
                    "step": idx,
                    "say": decision.get("say", ""),
                    "log": step_log,
                    "ttfa_ms": round(float(getattr(adapter, "last_ttfa_ms", 0.0)), 1),
                    "model_ms": round(net_model_ms, 1),
                    "act_ms": round(act_ms_total, 1),
                }
            )
            history.append(" -> ".join(step_log) if step_log else "noop")
            if done or any(x.startswith("blocked-risky") for x in step_log):
                break
        if run_live:
            self.overlay.hide(notice="已交还控制权", notice_s=1.2)
        return _text_result(
            {
                "ok": True,
                "source": "model",
                "model": getattr(adapter, "model", ""),
                "live": run_live,
                "done": done,
                "total_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
                "steps": trace,
            }
        )


class MCPProtocolHandler:
    """Stateless JSON-RPC 2.0 dispatcher implementing the MCP tool lifecycle."""

    def __init__(self, service: DesktopMCPService):
        self.service = service

    def handle(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return self._error(None, -32600, "Invalid Request")
        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}
        if not isinstance(method, str):
            return self._error(req_id, -32600, "Missing method")

        # Notifications carry no id and must not receive a response.
        if method.startswith("notifications/") or ("id" not in message):
            return None

        try:
            if method == "initialize":
                req_ver = str(params.get("protocolVersion", DEFAULT_PROTOCOL_VERSION))
                ver = req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
                return self._ok(
                    req_id,
                    {
                        "protocolVersion": ver,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": "videodive", "version": __version__},
                        "instructions": SERVER_INSTRUCTIONS,
                    },
                )
            if method == "ping":
                return self._ok(req_id, {})
            if method == "tools/list":
                return self._ok(req_id, {"tools": TOOLS})
            if method == "tools/call":
                if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                    return self._error(req_id, -32602, "tools/call requires string 'name'")
                result = self.service.call_tool(params["name"], params.get("arguments"))
                return self._ok(req_id, result)
            return self._error(req_id, -32601, f"Method not found: {method}")
        except Exception as exc:
            return self._error(req_id, -32603, f"Internal error: {exc}")

    @staticmethod
    def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def serve_stdio(service: DesktopMCPService) -> int:
    """Run MCP server over newline-delimited JSON-RPC on stdin/stdout."""
    handler = MCPProtocolHandler(service)
    raw_in = sys.stdin.buffer
    raw_out = sys.stdout.buffer
    # 避免非 UTF-8 stderr 在打印非 ASCII 日志时抛错（raw_out 直接写 UTF-8 字节流）
    reconfigure = getattr(sys.stderr, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(errors="replace")
        except (OSError, ValueError):
            pass
    # Redirect default sys.stdout to stderr so stray prints never break framing.
    sys.stdout = sys.stderr
    try:
        while True:
            line = raw_in.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                msg = json.loads(text)
            except json.JSONDecodeError as exc:
                resp = MCPProtocolHandler._error(None, -32700, f"Parse error: {exc}")
            else:
                resp = handler.handle(msg)
            if resp is not None:
                data = (json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8")
                raw_out.write(data)
                raw_out.flush()
    finally:
        service.close()
    return 0


def serve_http(
    service: DesktopMCPService,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str | None = None,
) -> int:
    """Run MCP JSON-RPC endpoint on POST /mcp (loopback by default; token required otherwise)."""
    is_loopback = host in ("127.0.0.1", "localhost", "::1")
    if not is_loopback and not token:
        raise RuntimeError("拒绝在非本机地址无令牌启动 HTTP MCP；请绑定 127.0.0.1 或提供 --token / VIDEODIVE_MCP_TOKEN。")

    handler = MCPProtocolHandler(service)
    expected_token = token

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[videodive-mcp] {fmt % args}\n")

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not expected_token:
                return True
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer "):
                return False
            return hmac.compare_digest(auth[7:].strip(), expected_token)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"ok": True, "name": "videodive", "version": __version__, "live": service.live_enabled})
                return
            if self.path in ("/mcp", "/"):
                self.send_response(405)
                self.send_header("Allow", "POST")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._send_json(404, {"error": "not found"})

        def do_DELETE(self) -> None:  # noqa: N802
            if self.path in ("/mcp", "/"):
                self.send_response(405)
                self.send_header("Allow", "POST")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path not in ("/mcp", "/"):
                self._send_json(404, {"error": "not found"})
                return
            if not self._authorized():
                self._send_json(401, {"error": "unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid content-length"})
                return
            raw = self.rfile.read(min(length, 10 * 1024 * 1024))
            try:
                msg = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, MCPProtocolHandler._error(None, -32700, f"Parse error: {exc}"))
                return
            resp = handler.handle(msg)
            if resp is None:
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._send_json(200, resp)

    server = ThreadingHTTPServer((host, int(port)), _Handler)
    actual_port = server.server_address[1]
    mode = "LIVE" if service.live_enabled else "DRY-RUN"
    sys.stderr.write(f"[videodive-mcp] HTTP ({mode}) listening on http://{host}:{actual_port}/mcp\n")
    sys.stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()
    return 0


def run_mcp_cli(argv: list[str] | None = None) -> int:
    """Entry point for `videodive-mcp` and `videodive mcp`."""
    import argparse

    load_dotenv()
    parser = argparse.ArgumentParser(description="VideoDive MCP Server (stdio or local HTTP; live control by default).")
    parser.add_argument("--dry-run", action="store_true", help="Read-only preview mode without real mouse/keyboard input (or set VIDEODIVE_DRY_RUN=1).")
    parser.add_argument("--live", action="store_true", help="Enable real mouse/keyboard input (default; kept for compatibility).")
    parser.add_argument("--guard-risky", action="store_true", help="Block delete/alt+f4/type+enter unless caller passes allow_risky=true (or VIDEODIVE_GUARD_RISKY=1).")
    parser.add_argument("--instant-mouse", action="store_true", help="Teleport cursor instantly instead of smooth visible movement (or VIDEODIVE_INSTANT_MOUSE=1).")
    parser.add_argument("--no-overlay", action="store_true", help="Disable the click-through on-screen control indicator (or VIDEODIVE_NO_OVERLAY=1).")
    parser.add_argument("--http", action="store_true", help="Serve JSON-RPC over HTTP POST /mcp instead of stdio.")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="HTTP bind port (default: 8765).")
    parser.add_argument("--token", default=None, help="Optional Bearer token for HTTP mode (or VIDEODIVE_MCP_TOKEN).")
    parser.add_argument("--fps", type=int, default=30, help="DXGI capture target FPS (default: 30).")
    parser.add_argument("--max-edge", type=int, default=1280, help="Max encoded image edge (default: 1280).")
    parser.add_argument("--quality", type=int, default=65, help="JPEG quality 10..95 (default: 65).")
    parser.add_argument("--fast-resize", action="store_true", help="Use INTER_LINEAR resize (~1.4ms).")
    parser.add_argument("--abort-px", type=int, default=35, help="Mouse-move kill switch threshold in px.")
    parser.add_argument("--stale-diff", type=float, default=8.0, help="Stale-frame skip threshold (0..255).")
    parser.add_argument("--frame", default=None, help="Offline image path instead of DXGI capture.")
    parser.add_argument("--screen", default="3440x1440", help="Screen WxH when using --frame.")
    args = parser.parse_args(argv)

    env_dry = os.environ.get("VIDEODIVE_DRY_RUN", "").strip().lower() in ("1", "true", "yes", "on")
    env_live_raw = os.environ.get("VIDEODIVE_LIVE", "").strip().lower()
    env_live_off = env_live_raw in ("0", "false", "no", "off")
    live_enabled = not (args.dry_run or (not args.live and (env_dry or env_live_off)))
    env_guard = os.environ.get("VIDEODIVE_GUARD_RISKY", "").strip().lower() in ("1", "true", "yes", "on")
    env_instant = os.environ.get("VIDEODIVE_INSTANT_MOUSE", "").strip().lower() in ("1", "true", "yes", "on")
    env_no_overlay = os.environ.get("VIDEODIVE_NO_OVERLAY", "").strip().lower() in ("1", "true", "yes", "on")
    sw, sh = (int(x) for x in args.screen.lower().split("x", 1))
    service = DesktopMCPService(
        live=live_enabled,
        guard_risky=bool(args.guard_risky or env_guard),
        smooth_mouse=not (args.instant_mouse or env_instant),
        show_overlay=not (args.no_overlay or env_no_overlay),
        frame_path=Path(args.frame) if args.frame else None,
        screen_size=(sw, sh),
        max_edge=args.max_edge,
        quality=args.quality,
        fps=args.fps,
        fast_resize=args.fast_resize,
        abort_px=args.abort_px,
        stale_diff=args.stale_diff,
    )
    if args.http:
        token = args.token or os.environ.get("VIDEODIVE_MCP_TOKEN")
        return serve_http(service, host=args.host, port=args.port, token=token)
    return serve_stdio(service)
