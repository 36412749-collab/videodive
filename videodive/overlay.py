"""Click-through, non-activating Win32 HUD overlay showing when VideoDive controls the PC."""

from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes
from typing import Any

OVERLAY_CLASS = "VideoDiveOverlayWnd"

# BGR COLORREF tuples: (accent_color, bg_color, border_px, label_prefix)
_THEMES: dict[str, tuple[int, int, str]] = {
    "acting": (0xD8B400, 0x1E1812, "VideoDive 控制中"),      # cyan #00B4D8
    "thinking": (0x0B9EF5, 0x1E1812, "VideoDive 思考中"),    # amber #F59E0B
    "aborted": (0x4444EF, 0x181420, "已交还控制权"),         # coral red #EF4444
    "done": (0x5EC522, 0x121E16, "操作完成"),                # green #22C55E
}


def _setup_win32() -> tuple[Any, Any, Any, Any] | None:
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    except OSError:
        return None

    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

    class WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HICON),
        ]

    class PAINTSTRUCT(ctypes.Structure):
        _fields_ = [
            ("hdc", wintypes.HDC),
            ("fErase", wintypes.BOOL),
            ("rcPaint", wintypes.RECT),
            ("fRestore", wintypes.BOOL),
            ("fIncUpdate", wintypes.BOOL),
            ("rgbReserved", wintypes.BYTE * 32),
        ]

    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.DefWindowProcW.restype = LRESULT
    user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
    user32.RegisterClassExW.restype = wintypes.ATOM
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT]
    user32.SetWindowPos.restype = wintypes.BOOL
    user32.SetLayeredWindowAttributes.argtypes = [wintypes.HWND, wintypes.COLORREF, wintypes.BYTE, wintypes.DWORD]
    user32.SetLayeredWindowAttributes.restype = wintypes.BOOL
    user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    user32.SetWindowRgn.argtypes = [wintypes.HWND, wintypes.HRGN, wintypes.BOOL]
    user32.SetWindowRgn.restype = ctypes.c_int
    user32.InvalidateRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT), wintypes.BOOL]
    user32.InvalidateRect.restype = wintypes.BOOL
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.BeginPaint.argtypes = [wintypes.HWND, ctypes.POINTER(PAINTSTRUCT)]
    user32.BeginPaint.restype = wintypes.HDC
    user32.EndPaint.argtypes = [wintypes.HWND, ctypes.POINTER(PAINTSTRUCT)]
    user32.EndPaint.restype = wintypes.BOOL
    user32.FillRect.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.HBRUSH]
    user32.FillRect.restype = ctypes.c_int
    user32.DrawTextW.argtypes = [wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(wintypes.RECT), wintypes.UINT]
    user32.DrawTextW.restype = ctypes.c_int
    user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
    user32.PeekMessageW.restype = wintypes.BOOL
    user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.TranslateMessage.restype = wintypes.BOOL
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.DispatchMessageW.restype = LRESULT
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    user32.DestroyWindow.restype = wintypes.BOOL
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int

    gdi32.CreateSolidBrush.argtypes = [wintypes.COLORREF]
    gdi32.CreateSolidBrush.restype = wintypes.HBRUSH
    gdi32.CreatePen.argtypes = [ctypes.c_int, ctypes.c_int, wintypes.COLORREF]
    gdi32.CreatePen.restype = wintypes.HPEN
    gdi32.CreateRoundRectRgn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    gdi32.CreateRoundRectRgn.restype = wintypes.HRGN
    gdi32.CreateFontW.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR,
    ]
    gdi32.CreateFontW.restype = wintypes.HFONT
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]
    gdi32.SetBkMode.restype = ctypes.c_int
    gdi32.SetTextColor.argtypes = [wintypes.HDC, wintypes.COLORREF]
    gdi32.SetTextColor.restype = wintypes.COLORREF
    gdi32.Ellipse.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    gdi32.Ellipse.restype = wintypes.BOOL
    gdi32.RoundRect.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    gdi32.RoundRect.restype = wintypes.BOOL

    return user32, gdi32, kernel32, (WNDPROC, WNDCLASSEXW, PAINTSTRUCT)


def _current_desktop_isolated() -> bool:
    try:
        u = ctypes.WinDLL("user32", use_last_error=True)
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        hdesk = u.GetThreadDesktop(k.GetCurrentThreadId())
        buf = ctypes.create_unicode_buffer(128)
        u.GetUserObjectInformationW(hdesk, 2, buf, ctypes.sizeof(buf), ctypes.byref(ctypes.c_uint()))
        return buf.value.lower().startswith("exebox")
    except Exception:
        return True


def _display_width(text: str) -> int:
    total = 0
    for ch in text:
        total += 2 if ord(ch) > 0x2E7F else 1
    return total


class ControlOverlay:
    """Lazy-started, click-through screen border + top status pill."""

    def __init__(self, *, enabled: bool = True):
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._state = "hidden"
        self._text = ""
        self._visible = False
        self._expire_at = 0.0
        self._dirty = False
        self._stop = False
        self._thread: threading.Thread | None = None
        self._wndproc_ref: Any = None
        self._pill_hwnd = 0
        self._border_hwnds: list[int] = []
        self._last_pill_w = 0

    @property
    def active(self) -> bool:
        with self._lock:
            return self._visible and self._state in ("acting", "thinking") and time.monotonic() < self._expire_at

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "visible": self._visible,
                "state": self._state,
                "text": self._text,
            }

    def _ensure_thread(self) -> None:
        if not self.enabled or self._stop or self._thread is not None:
            return
        if _current_desktop_isolated():
            self.enabled = False
            return
        self._thread = threading.Thread(target=self._run_loop, name="videodive-overlay", daemon=True)
        self._thread.start()

    def show(self, state: str, detail: str = "", *, duration_s: float = 30.0) -> None:
        theme = _THEMES.get(state, _THEMES["acting"])
        prefix = theme[2]
        clean = " ".join(str(detail).split()).strip()[:80]
        if state == "acting":
            label = f"{prefix} · {clean}（晃动鼠标立即接管）" if clean else f"{prefix}（晃动鼠标立即接管）"
        elif state == "thinking":
            label = f"{prefix} · {clean}（晃动鼠标立即接管）" if clean else f"{prefix} · 请勿动鼠标（晃动即接管）"
        elif clean:
            label = f"{prefix} · {clean}"
        else:
            label = prefix
        with self._lock:
            self._state = state if state in _THEMES else "acting"
            self._text = label
            self._visible = True
            self._expire_at = time.monotonic() + max(0.2, float(duration_s))
            self._dirty = True
            self._ensure_thread()

    def hide(self, *, notice: str | None = None, notice_s: float = 1.2) -> None:
        if notice is not None:
            self.show("done", notice, duration_s=notice_s)
            return
        with self._lock:
            if not self._visible and self._state == "hidden":
                return
            self._visible = False
            self._state = "hidden"
            self._text = ""
            self._expire_at = 0.0
            self._dirty = True

    def close(self) -> None:
        with self._lock:
            self._stop = True
            self._visible = False
            self._dirty = True
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)

    def _run_loop(self) -> None:  # pragma: no cover - Win32 GUI message loop
        apis = _setup_win32()
        if apis is None:
            return
        user32, gdi32, kernel32, types_ = apis
        WNDPROC, WNDCLASSEXW, PAINTSTRUCT = types_

        WS_POPUP = 0x80000000
        WS_EX_TOPMOST = 0x00000008
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_LAYERED = 0x00080000
        WS_EX_NOACTIVATE = 0x08000000
        LWA_ALPHA = 0x02
        WDA_EXCLUDEFROMCAPTURE = 0x11
        WM_PAINT = 0x000F
        WM_ERASEBKGND = 0x0014
        SW_HIDE = 0
        SW_SHOWNOACTIVATE = 4
        HWND_TOPMOST = ctypes.c_void_p(-1)
        SWP_NOACTIVATE = 0x0010
        PM_REMOVE = 0x0001
        TRANSPARENT = 1
        DT_VCENTER = 0x04
        DT_SINGLELINE = 0x20
        DT_LEFT = 0x00
        DT_END_ELLIPSIS = 0x8000

        sh = max(720, int(user32.GetSystemMetrics(1) or 1080))
        sw = max(1024, int(user32.GetSystemMetrics(0) or 1920))
        scale = max(1.0, min(1.8, sh / 1080.0))
        border_px = max(4, round(4 * scale))
        pill_h = max(36, round(38 * scale))
        font_h = -max(15, round(15 * scale))
        font = gdi32.CreateFontW(font_h, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, "Microsoft YaHei UI")

        def wndproc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
            if msg == WM_ERASEBKGND:
                return 1
            if msg == WM_PAINT:
                ps = PAINTSTRUCT()
                hdc = user32.BeginPaint(hwnd, ctypes.byref(ps))
                if hdc:
                    with self._lock:
                        st = self._state
                        txt = self._text
                    accent, bg, _ = _THEMES.get(st, _THEMES["acting"])
                    rc = wintypes.RECT()
                    user32.GetClientRect(hwnd, ctypes.byref(rc))
                    if hwnd == self._pill_hwnd:
                        bg_brush = gdi32.CreateSolidBrush(bg)
                        pen = gdi32.CreatePen(0, max(2, round(2 * scale)), accent)
                        old_b = gdi32.SelectObject(hdc, bg_brush)
                        old_p = gdi32.SelectObject(hdc, pen)
                        gdi32.RoundRect(hdc, 1, 1, rc.right - 1, rc.bottom - 1, pill_h, pill_h)
                        gdi32.SelectObject(hdc, old_b)
                        gdi32.SelectObject(hdc, old_p)
                        gdi32.DeleteObject(bg_brush)
                        gdi32.DeleteObject(pen)

                        dot_r = max(5, round(5 * scale))
                        dot_x = round(20 * scale)
                        dot_y = (rc.bottom - rc.top) // 2
                        dot_brush = gdi32.CreateSolidBrush(accent)
                        dot_pen = gdi32.CreatePen(0, 1, accent)
                        old_b2 = gdi32.SelectObject(hdc, dot_brush)
                        old_p2 = gdi32.SelectObject(hdc, dot_pen)
                        gdi32.Ellipse(hdc, dot_x - dot_r, dot_y - dot_r, dot_x + dot_r, dot_y + dot_r)
                        gdi32.SelectObject(hdc, old_b2)
                        gdi32.SelectObject(hdc, old_p2)
                        gdi32.DeleteObject(dot_brush)
                        gdi32.DeleteObject(dot_pen)

                        gdi32.SetBkMode(hdc, TRANSPARENT)
                        gdi32.SetTextColor(hdc, 0x00F5F5F5)
                        old_f = gdi32.SelectObject(hdc, font) if font else None
                        trc = wintypes.RECT(dot_x + dot_r + round(10 * scale), 0, rc.right - round(16 * scale), rc.bottom)
                        user32.DrawTextW(hdc, txt, -1, ctypes.byref(trc), DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS)
                        if old_f:
                            gdi32.SelectObject(hdc, old_f)
                    else:
                        brush = gdi32.CreateSolidBrush(accent)
                        user32.FillRect(hdc, ctypes.byref(rc), brush)
                        gdi32.DeleteObject(brush)
                    user32.EndPaint(hwnd, ctypes.byref(ps))
                return 0
            return int(user32.DefWindowProcW(hwnd, msg, wparam, lparam))

        self._wndproc_ref = WNDPROC(wndproc)
        hinst = kernel32.GetModuleHandleW(None)
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = hinst
        wc.lpszClassName = OVERLAY_CLASS
        user32.RegisterClassExW(ctypes.byref(wc))

        ex = WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_LAYERED | WS_EX_NOACTIVATE

        def make_wnd(x: int, y: int, w: int, h: int, alpha: int) -> int:
            hwnd = int(user32.CreateWindowExW(ex, OVERLAY_CLASS, "", WS_POPUP, x, y, w, h, None, None, hinst, None) or 0)
            if hwnd:
                user32.SetLayeredWindowAttributes(hwnd, 0, alpha, LWA_ALPHA)
                # Exclude overlay from DXGI screen capture so it never disturbs frame_diff or OCR.
                user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
            return hwnd

        self._border_hwnds = [
            make_wnd(0, 0, sw, border_px, 210),
            make_wnd(0, sh - border_px, sw, border_px, 210),
            make_wnd(0, 0, border_px, sh, 210),
            make_wnd(sw - border_px, 0, border_px, sh, 210),
        ]
        self._pill_hwnd = make_wnd((sw - 420) // 2, round(14 * scale), 420, pill_h, 235)
        all_hwnds = [h for h in (*self._border_hwnds, self._pill_hwnd) if h]
        msg = wintypes.MSG()
        try:
            while True:
                while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
                with self._lock:
                    if self._stop:
                        break
                    if self._visible and self._expire_at and time.monotonic() >= self._expire_at:
                        self._visible = False
                        self._state = "hidden"
                        self._text = ""
                        self._dirty = True
                    dirty = self._dirty
                    visible = self._visible
                    txt = self._text
                    self._dirty = False
                if dirty:
                    if visible and self._pill_hwnd:
                        pw = min(sw - round(80 * scale), max(round(280 * scale), round((_display_width(txt) * 8.5 + 72) * scale)))
                        if pw != self._last_pill_w:
                            px = (sw - pw) // 2
                            user32.SetWindowPos(self._pill_hwnd, HWND_TOPMOST, px, round(14 * scale), pw, pill_h, SWP_NOACTIVATE)
                            rgn = gdi32.CreateRoundRectRgn(0, 0, pw + 1, pill_h + 1, pill_h, pill_h)
                            if rgn:
                                user32.SetWindowRgn(self._pill_hwnd, rgn, True)
                            self._last_pill_w = pw
                        for h in all_hwnds:
                            user32.ShowWindow(h, SW_SHOWNOACTIVATE)
                            user32.InvalidateRect(h, None, False)
                    else:
                        for h in all_hwnds:
                            user32.ShowWindow(h, SW_HIDE)
                time.sleep(0.03)
        finally:
            for h in all_hwnds:
                try:
                    user32.DestroyWindow(h)
                except Exception:
                    pass
            if font:
                gdi32.DeleteObject(font)
