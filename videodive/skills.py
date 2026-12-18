"""Semantic Skill store for ~50ms zero-token replay of repeated desktop workflows."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .uia import UIElement, UISnapshot

_SAFE_NAME = re.compile(r"^[a-zA-Z0-9_\-\u4e00-\u9fff]{1,64}$")


def default_skills_dir() -> Path:
    override = os.environ.get("VIDEODIVE_SKILLS_DIR")
    if override:
        return Path(override)
    try:
        return Path.home() / ".videodive" / "skills"
    except RuntimeError:
        return Path.cwd() / ".videodive" / "skills"


@dataclass
class Skill:
    name: str
    description: str = ""
    window_hint: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    runs: int = 0

    def to_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "window_hint": self.window_hint,
            "step_count": len(self.steps),
            "runs": self.runs,
        }


def _validate_name(name: str) -> str:
    clean = name.strip()
    if not _SAFE_NAME.match(clean):
        raise ValueError(f"技能名不合法: {name!r}（仅允许中英文、数字、下划线、短横线，1..64 字符）")
    return clean


def compile_actions_with_ui(actions: list[dict[str, Any]], ui: UISnapshot | None = None) -> list[dict[str, Any]]:
    """Enrich actions referencing transient UIA `ref` IDs with durable `(ui_name, ui_kind)` anchors."""
    by_ref: dict[int, UIElement] = {el.ref: el for el in ui.elements} if ui else {}
    compiled: list[dict[str, Any]] = []
    for act in actions:
        if not isinstance(act, dict):
            continue
        item = dict(act)
        ref = item.get("ref")
        if isinstance(ref, int) and not isinstance(ref, bool) and ref in by_ref:
            el = by_ref[ref]
            item.pop("ref", None)
            item["ui_name"] = el.name
            item["ui_kind"] = el.kind
            item.setdefault("strict_ui", True)
        compiled.append(item)
    return compiled


def resolve_skill_step(step: dict[str, Any], ui: UISnapshot | None = None) -> dict[str, Any]:
    """Resolve a saved semantic skill step back into a runnable action dict against current UIA."""
    item = dict(step)
    ui_name = item.pop("ui_name", None)
    ui_kind = item.pop("ui_kind", None)
    strict_ui = bool(item.pop("strict_ui", True))
    if not ui_name:
        return item

    needle = str(ui_name).strip().lower()
    kind_needle = str(ui_kind).strip().lower() if ui_kind else None
    elements = ui.elements if ui else []

    exact = [
        el
        for el in elements
        if el.name.strip().lower() == needle and (kind_needle is None or el.kind.lower() == kind_needle)
    ]
    partial = [
        el
        for el in elements
        if needle in el.name.strip().lower() and (kind_needle is None or el.kind.lower() == kind_needle)
    ]
    matches = exact or partial
    if matches:
        item["ref"] = matches[0].ref
        return item

    if not strict_ui and "x" in item and "y" in item:
        return item
    raise LookupError(f"回放技能失败：当前窗口未找到控件 {ui_name!r} ({ui_kind or '*'})")


class SkillStore:
    def __init__(self, base_dir: Path | None = None):
        self.base_dir = Path(base_dir) if base_dir is not None else default_skills_dir()

    def _path(self, name: str) -> Path:
        return self.base_dir / f"{_validate_name(name)}.json"

    def save(self, skill: Skill) -> Path:
        path = self._path(skill.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(skill), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def get(self, name: str) -> Skill | None:
        path = self._path(name)
        if not path.is_file():
            return None
        data = json.loads(path.read_text("utf-8"))
        return Skill(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            window_hint=str(data.get("window_hint", "")),
            steps=list(data.get("steps") or []),
            created_at=float(data.get("created_at", 0.0)),
            runs=int(data.get("runs", 0)),
        )

    def list(self) -> list[Skill]:
        if not self.base_dir.is_dir():
            return []
        skills: list[Skill] = []
        for path in sorted(self.base_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text("utf-8"))
                skills.append(
                    Skill(
                        name=str(data["name"]),
                        description=str(data.get("description", "")),
                        window_hint=str(data.get("window_hint", "")),
                        steps=list(data.get("steps") or []),
                        created_at=float(data.get("created_at", 0.0)),
                        runs=int(data.get("runs", 0)),
                    )
                )
            except Exception:
                continue
        return skills

    def delete(self, name: str) -> bool:
        path = self._path(name)
        if path.is_file():
            path.unlink()
            return True
        return False

    def match_task(self, task: str) -> Skill | None:
        needle = task.strip().lower()
        if not needle:
            return None
        for sk in self.list():
            if sk.name.lower() == needle or (sk.description and sk.description.strip().lower() == needle):
                return sk
        return None
