"""Fast Windows UI Automation snapshot for zero-latency, exact-coordinate clicking."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

try:
    import uiautomation as auto  # type: ignore
except ImportError:  # pragma: no cover - optional Windows acceleration
    auto = None

_SHORT_TYPE: dict[str, str] = {
    "ButtonControl": "btn",
    "EditControl": "edit",
    "DocumentControl": "doc",
    "MenuItemControl": "menu",
    "TabItemControl": "tab",
    "ListItemControl": "item",
    "HyperlinkControl": "link",
    "CheckBoxControl": "chk",
    "RadioButtonControl": "radio",
    "ComboBoxControl": "combo",
    "TreeItemControl": "tree",
}


@dataclass(frozen=True)
class UIElement:
    ref: int
    name: str
    kind: str
    x: int
    y: int
    rect: tuple[int, int, int, int]


@dataclass
class UISnapshot:
    window_title: str = ""
    elements: list[UIElement] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def ref_map(self) -> dict[int, tuple[int, int]]:
        return {el.ref: (el.x, el.y) for el in self.elements}

    def format_text(self) -> str:
        if not self.elements and not self.window_title:
            return ""
        lines: list[str] = []
        if self.window_title:
            lines.append(f"前台窗口: {self.window_title[:80]}")
        if self.elements:
            lines.append("可交互控件（优先用 ref 精确点击）:")
            for el in self.elements:
                label = el.name.replace("\n", " ").replace('"', "'")[:50]
                lines.append(f'[{el.ref}] {el.kind} "{label}"')
        return "\n".join(lines)


def _walk_foreground(
    *,
    max_elements: int,
    max_depth: int,
    deadline: float,
    out: dict[str, Any],
) -> None:
    if auto is None:
        return
    try:
        with auto.UIAutomationInitializerInThread():
            root = auto.GetForegroundControl()
            if root is None:
                return
            out["title"] = (getattr(root, "Name", "") or "").strip()
            queue: deque[tuple[Any, int]] = deque([(root, 0)])
            seen_pos: set[tuple[int, int, str]] = set()
            elements: list[UIElement] = []
            while queue and len(elements) < max_elements and time.perf_counter() < deadline:
                ctrl, depth = queue.popleft()
                if depth > 0:
                    ctype = getattr(ctrl, "ControlTypeName", "")
                    short = _SHORT_TYPE.get(ctype)
                    if short is not None:
                        try:
                            if getattr(ctrl, "IsOffscreen", False):
                                continue
                            name = (getattr(ctrl, "Name", "") or "").strip()
                            if not name and short not in ("edit", "doc"):
                                continue
                            rect = ctrl.BoundingRectangle
                            if rect is None:
                                continue
                            left, top, right, bottom = int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
                            if right - left <= 2 or bottom - top <= 2:
                                continue
                            cx = (left + right) // 2
                            cy = (top + bottom) // 2
                            key = (cx // 6, cy // 6, name[:24])
                            if key not in seen_pos:
                                seen_pos.add(key)
                                elements.append(
                                    UIElement(
                                        ref=len(elements) + 1,
                                        name=name or short,
                                        kind=short,
                                        x=cx,
                                        y=cy,
                                        rect=(left, top, right, bottom),
                                    )
                                )
                        except Exception:
                            pass
                if depth < max_depth:
                    try:
                        children = ctrl.GetChildren()
                    except Exception:
                        children = ()
                    for child in children:
                        if time.perf_counter() >= deadline:
                            break
                        queue.append((child, depth + 1))
            out["elements"] = elements
    except Exception:
        # Silently degrade on isolated desktops or restricted UAC windows.
        return


def capture_ui_snapshot(
    *,
    max_elements: int = 45,
    max_depth: int = 7,
    timeout_ms: int = 120,
) -> UISnapshot:
    """Collect interactive controls of the foreground window within a strict time budget."""
    if auto is None:
        return UISnapshot()
    t0 = time.perf_counter()
    budget = max(0.02, timeout_ms / 1000.0)
    out: dict[str, Any] = {"title": "", "elements": []}
    thread = threading.Thread(
        target=_walk_foreground,
        kwargs={
            "max_elements": max_elements,
            "max_depth": max_depth,
            "deadline": t0 + budget,
            "out": out,
        },
        name="uia-probe",
        daemon=True,
    )
    thread.start()
    thread.join(timeout=budget + 0.05)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return UISnapshot(
        window_title=out["title"],
        elements=list(out["elements"]),
        elapsed_ms=elapsed_ms,
    )
