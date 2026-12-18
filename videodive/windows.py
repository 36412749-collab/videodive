"""Pure-Win32 top-level window enumeration and activation (zero extra dependencies)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetWindowLongW.restype = wintypes.LONG
user32.GetForegroundWindow.argtypes = []
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
user32.AttachThreadInput.restype = wintypes.BOOL
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL
user32.BringWindowToTop.argtypes = [wintypes.HWND]
user32.BringWindowToTop.restype = wintypes.BOOL
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.ShowWindow.restype = wintypes.BOOL
user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT]
user32.SetWindowPos.restype = wintypes.BOOL
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.IsIconic.argtypes = [wintypes.HWND]
user32.IsIconic.restype = wintypes.BOOL
user32.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_size_t]
user32.keybd_event.restype = None
kernel32.GetCurrentThreadId.argtypes = []
kernel32.GetCurrentThreadId.restype = wintypes.DWORD
try:
    dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
    dwmapi.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
except OSError:
    dwmapi = None

SW_MAXIMIZE = 3
SW_SHOW = 5
SW_MINIMIZE = 6
SW_RESTORE = 9
HWND_TOPMOST = ctypes.c_void_p(-1)
HWND_NOTOPMOST = ctypes.c_void_p(-2)
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_SHOWWINDOW = 0x0040
VK_MENU = 0x12
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
DWMWA_CLOAKED = 14
_OFFSCREEN_LIMIT = 16000
_IGNORED_CLASSES = frozenset({
    "Progman",
    "WorkerW",
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "CEF-OSC-WIDGET",
    "Windows.UI.Core.CoreWindow",
    "VideoDiveOverlayWnd",
})


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    class_name: str
    rect: tuple[int, int, int, int]
    active: bool
    minimized: bool

    def to_dict(self) -> dict:
        return {
            "hwnd": self.hwnd,
            "title": self.title,
            "class_name": self.class_name,
            "rect": list(self.rect),
            "active": self.active,
            "minimized": self.minimized,
        }


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


def _get_window_text(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value.strip()


def _get_class_name(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(128)
    n = user32.GetClassNameW(hwnd, buf, 128)
    return buf.value[:n].strip() if n > 0 else ""


def _is_cloaked(hwnd: int) -> bool:
    if dwmapi is None:
        return False
    cloaked = wintypes.DWORD(0)
    try:
        hr = dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
        return hr == 0 and bool(cloaked.value)
    except Exception:
        return False


def _is_noise_window(class_name: str, rect: tuple[int, int, int, int], *, minimized: bool, ex_style: int, cloaked: bool) -> bool:
    if cloaked:
        return True
    if class_name in _IGNORED_CLASSES:
        return True
    if ex_style & WS_EX_TOOLWINDOW:
        return True
    if not minimized and (abs(rect[0]) >= _OFFSCREEN_LIMIT or abs(rect[1]) >= _OFFSCREEN_LIMIT):
        return True
    return False


def _read_window(hwnd: int, fg_hwnd: int, *, include_system: bool = False) -> WindowInfo | None:
    if not user32.IsWindowVisible(hwnd):
        return None
    title = _get_window_text(hwnd)
    if not title:
        return None
    rect = _RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    minimized = bool(user32.IsIconic(hwnd))
    width = int(rect.right - rect.left)
    height = int(rect.bottom - rect.top)
    if not minimized and (width <= 10 or height <= 10):
        return None
    class_name = _get_class_name(hwnd)
    bounds = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
    if not include_system:
        ex_style = int(user32.GetWindowLongW(hwnd, GWL_EXSTYLE) or 0)
        if _is_noise_window(class_name, bounds, minimized=minimized, ex_style=ex_style, cloaked=_is_cloaked(hwnd)):
            return None
    return WindowInfo(
        hwnd=int(hwnd),
        title=title[:120],
        class_name=class_name,
        rect=bounds,
        active=int(hwnd) == int(fg_hwnd),
        minimized=minimized,
    )


def list_windows(*, limit: int = 30, include_system: bool = False) -> list[WindowInfo]:
    """List visible top-level windows on the current desktop, active window first."""
    fg = int(user32.GetForegroundWindow() or 0)
    items: list[WindowInfo] = []

    def callback(hwnd: int, _lparam: int) -> bool:
        try:
            info = _read_window(hwnd, fg, include_system=include_system)
            if info is not None:
                items.append(info)
        except Exception:
            pass
        return True

    proc = _WNDENUMPROC(callback)
    if not user32.EnumWindows(proc, 0):
        return []
    items.sort(key=lambda w: (not w.active, w.minimized, w.title.lower()))
    return items[: max(1, int(limit))]


def foreground_hwnd() -> int:
    """Return the current foreground window handle (0 if none / isolated desktop)."""
    try:
        return int(user32.GetForegroundWindow() or 0)
    except Exception:
        return 0


def _raise_to_foreground(hwnd: int) -> None:
    """Bring a window to the foreground, handling Windows foreground-lock reliably."""
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    if foreground_hwnd() == hwnd:
        return

    fg = foreground_hwnd()
    cur_tid = int(kernel32.GetCurrentThreadId())
    fg_tid = int(user32.GetWindowThreadProcessId(fg, None)) if fg else 0
    tgt_tid = int(user32.GetWindowThreadProcessId(hwnd, None))
    attached: list[int] = []
    try:
        for tid in (fg_tid, tgt_tid):
            if tid and tid != cur_tid and tid not in attached:
                if user32.AttachThreadInput(cur_tid, tid, True):
                    attached.append(tid)
        flags = SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW
        user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, flags)
        user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, flags)
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
    finally:
        for tid in reversed(attached):
            try:
                user32.AttachThreadInput(cur_tid, tid, False)
            except Exception:
                pass

    if foreground_hwnd() == hwnd:
        return

    # Final fallback: brief extended-Alt pulse satisfies Windows foreground lock for background servers.
    try:
        user32.keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY, 0)
        try:
            user32.SetForegroundWindow(hwnd)
        finally:
            user32.keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
    except Exception:
        pass


def focus_window(
    *,
    hwnd: int | None = None,
    title: str | None = None,
    restore: bool = True,
) -> WindowInfo:
    """Activate and bring a window to the foreground by HWND or title substring."""
    if hwnd is None and (not title or not title.strip()):
        raise ValueError("需要提供 hwnd 或 title")
    windows = list_windows(limit=200)
    target: WindowInfo | None = None
    if hwnd is not None:
        target = next((w for w in windows if w.hwnd == int(hwnd)), None)
        if target is None:
            raise LookupError(f"未找到可见窗口 hwnd={hwnd}")
    else:
        assert title is not None
        needle = title.strip().lower()
        exact = [w for w in windows if w.title.lower() == needle]
        partial = [w for w in windows if needle in w.title.lower()]
        matches = exact or partial
        if not matches:
            raise LookupError(f"未找到标题包含 {title!r} 的可见窗口")
        target = matches[0]

    if restore and target.minimized:
        user32.ShowWindow(target.hwnd, SW_RESTORE)
    else:
        user32.ShowWindow(target.hwnd, SW_SHOW)
    _raise_to_foreground(target.hwnd)
    fg = foreground_hwnd()
    refreshed = _read_window(target.hwnd, fg)
    return refreshed or target


def window_action(
    action: str,
    *,
    hwnd: int | None = None,
    title: str | None = None,
    restore: bool = True,
) -> WindowInfo:
    """Perform focus / minimize / maximize / restore on a visible window."""
    act = str(action or "focus").strip().lower()
    if act == "focus":
        return focus_window(hwnd=hwnd, title=title, restore=restore)
    if act not in ("minimize", "maximize", "restore"):
        raise ValueError(f"不支持的窗口操作: {action!r}")
    if hwnd is None and (not title or not title.strip()):
        raise ValueError("需要提供 hwnd 或 title")
    windows = list_windows(limit=200)
    if hwnd is not None:
        target = next((w for w in windows if w.hwnd == int(hwnd)), None)
        if target is None:
            raise LookupError(f"未找到可见窗口 hwnd={hwnd}")
    else:
        assert title is not None
        needle = title.strip().lower()
        exact = [w for w in windows if w.title.lower() == needle]
        matches = exact or [w for w in windows if needle in w.title.lower()]
        if not matches:
            raise LookupError(f"未找到标题包含 {title!r} 的可见窗口")
        target = matches[0]
    if act == "minimize":
        user32.ShowWindow(target.hwnd, SW_MINIMIZE)
    elif act == "maximize":
        user32.ShowWindow(target.hwnd, SW_MAXIMIZE)
        _raise_to_foreground(target.hwnd)
    else:
        user32.ShowWindow(target.hwnd, SW_RESTORE)
        _raise_to_foreground(target.hwnd)
    fg = foreground_hwnd()
    refreshed = _read_window(target.hwnd, fg)
    return refreshed or target
