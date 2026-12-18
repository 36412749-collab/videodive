"""Zero-dependency .env loader and MCP client configuration generator."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from .providers import PRESETS


def default_env_paths() -> list[Path]:
    pkg_root = Path(__file__).resolve().parent.parent
    candidates = [
        Path.cwd() / ".env",
        pkg_root / ".env",
    ]
    try:
        candidates.append(Path.home() / ".videodive" / ".env")
    except RuntimeError:
        pass
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        try:
            key = path.resolve()
        except OSError:
            key = path
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _parse_env_line(line: str) -> tuple[str, str] | None:
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    if text.startswith("export ") and len(text) > 7:
        text = text[7:].strip()
    if "=" not in text:
        return None
    key, value = text.split("=", 1)
    key = key.strip()
    if not key or not all(ch.isalnum() or ch == "_" for ch in key):
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        value = value[1:-1]
    elif " #" in value:
        value = value.split(" #", 1)[0].rstrip()
    return key, value


def load_dotenv(paths: list[Path] | None = None, *, override: bool = False) -> list[Path]:
    """Load KEY=VALUE pairs from .env files into os.environ without overriding existing vars."""
    loaded: list[Path] = []
    for path in (paths if paths is not None else default_env_paths()):
        if not path.is_file():
            continue
        try:
            raw = path.read_text("utf-8")
        except OSError:
            continue
        for line in raw.splitlines():
            parsed = _parse_env_line(line)
            if parsed is None:
                continue
            key, value = parsed
            if override or key not in os.environ:
                os.environ[key] = value
        loaded.append(path)
    return loaded


def detected_providers() -> list[str]:
    """Return provider preset names that are ready (local or have env key set)."""
    ready: list[str] = []
    for name, preset in PRESETS.items():
        if name == "mock":
            continue
        if not preset.requires_key:
            ready.append(name)
        elif (preset.env_key and os.environ.get(preset.env_key)) or (
            preset.fallback_env and os.environ.get(preset.fallback_env)
        ):
            ready.append(name)
    return ready


def resolve_mcp_command(*, live: bool = True, prefer_python: bool = False) -> tuple[str, list[str]]:
    exe = None if prefer_python else shutil.which("videodive-mcp")
    if exe:
        return exe, ([] if live else ["--dry-run"])
    args = ["-m", "videodive", "mcp"]
    if not live:
        args.append("--dry-run")
    return sys.executable, args


def build_mcp_entry(*, live: bool = True, http_url: str | None = None) -> dict[str, Any]:
    if http_url:
        return {"url": http_url}
    cmd, args = resolve_mcp_command(live=live)
    return {
        "command": cmd,
        "args": args,
        "env": {
            "PYTHONUTF8": "1",
        },
    }


def format_mcp_config(
    client: str = "all",
    *,
    live: bool = True,
    http_url: str | None = None,
) -> str:
    """Render ready-to-paste MCP server config for popular Agent clients."""
    entry = build_mcp_entry(live=live, http_url=http_url)
    json_block = json.dumps({"mcpServers": {"videodive": entry}}, ensure_ascii=False, indent=2)

    if client in ("json", "antigravity", "claude", "cursor", "windsurf", "cline", "cherry", "openclaw"):
        return json_block

    if client == "codex":
        if http_url:
            return f'[mcp_servers.videodive]\nurl = "{http_url}"\n'
        cmd = entry["command"].replace("\\", "\\\\")
        args_str = ", ".join(json.dumps(a) for a in entry["args"])
        return (
            "[mcp_servers.videodive]\n"
            f'command = "{cmd}"\n'
            f"args = [{args_str}]\n"
            'env = { PYTHONUTF8 = "1" }\n'
        )

    if client == "claude-code":
        cmd = entry["command"]
        args = " ".join(entry["args"])
        return f"claude mcp add videodive -- {cmd} {args}".strip()

    sections = [
        "# Antigravity / Claude Desktop / Cursor / Windsurf / Cline / OpenClaw (mcp_config.json / mcp.json)",
        json_block,
        "",
        "# OpenAI Codex (config.toml)",
        format_mcp_config("codex", live=live, http_url=http_url).rstrip(),
        "",
        "# Claude Code CLI",
        format_mcp_config("claude-code", live=live, http_url=http_url),
        "",
        "# Tip: MCP runs in live control mode by default; pass --dry-run for read-only preview.",
    ]
    return "\n".join(sections)
