<div align="center">

# VideoDive

**MCP-first, low-latency Windows desktop eyes & hands for any AI agent.**

Give **Antigravity, Cursor, OpenAI Codex, DeepSeek Harness, Claude Code, Windsurf, Cline, Cherry Studio, or OpenClaw** instant Windows control — no 150 MB Electron app, no extra chat window, no extra API key required.

[English](README.md) · [简体中文](README_ZH.md)

[![CI](https://github.com/36412749-collab/videodive/actions/workflows/ci.yml/badge.svg)](https://github.com/36412749-collab/videodive/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/36412749-collab/videodive?color=orange)](https://github.com/36412749-collab/videodive/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Platform: Windows](https://img.shields.io/badge/platform-Windows%2010%2F11-0078D6.svg)](https://www.microsoft.com/windows)
[![MCP Compatible](https://img.shields.io/badge/MCP-stdio%20%2B%20HTTP-22c55e.svg)](https://modelcontextprotocol.io/)

<br/>

![VideoDive 4-AI MCP Demo](docs/assets/demo-4ai.gif)

*Live capture (zero privacy exposure): **Cursor (Grok 4.7)**, **OpenAI Codex (GPT-6.3)**, **DeepSeek Harness (V4-Pro)**, and **Antigravity (Gemini 4 Neon)** taking turns typing into the same Windows Notepad via one shared `videodive-mcp` server.*

```bash
pip install "videodive[all] @ git+https://github.com/36412749-collab/videodive.git"
```

</div>

---

## Why VideoDive?

Most "computer-use" tools and desktop clones repeat the same slow loop: take a full-screen screenshot (100–300 ms) → upload pixels → wait for a model to guess coordinates → miss by 20 px → sleep → repeat.

**VideoDive** takes a different approach:

1. **MCP-first, zero extra chat window** — Pure-stdlib JSON-RPC 2.0 MCP server (`stdio` + loopback `HTTP`). Plug it into the AI agent you already use. Real-world verified across **Antigravity (Gemini 4 Neon), Cursor (Grok 4.7), OpenAI Codex (GPT-6.3), and DeepSeek Harness (V4-Pro)**.
2. **UIA-first, auto-image fallback** — `desktop_see` returns the foreground Windows UI Automation control tree with short `ref` IDs (`13–58 ms` on real desktop) with zero vision tokens when rich controls exist, and automatically attaches a JPEG frame when UIA is empty or chrome-only (e.g. Electron title-bar buttons).
3. **Hot DXGI stream + on-demand OpenCV encoding** — Background DXGI capture stays warm with **0 idle JPEG encoding**; encoding a 3440×1440 frame to 1280×536 takes **`3.21 ms`** (`0.94 ms` with `--fast-resize` at 1024 px).
4. **60-step compound batches + window ops + local stale guard** — Chain up to **60** actions in one MCP call (`focus`, `minimize`, `maximize`, `restore`, `move`, `click`, `double_click`, `type` with full UTF-16/emoji, chords like `win+r` / `ctrl+shift+s`, `scroll`, `wait`, `done`). Waits > 250 ms exit early after the screen changes and settles; stale-frame guard checks **foreground window switch + local patch around the pointer target** (so playing videos elsewhere won't block clicking a chat box); `observe_after` returns fresh UIA/image in one round-trip.
5. **Smooth visible cursor + click-through HUD overlay** — Cursor glides smoothly with cubic ease-out (`100–260 ms`, toggle off via `--instant-mouse`). While active, a pure-Win32 border and top status pill show **acting / thinking / done / aborted** without stealing focus or blocking clicks, and sets `WDA_EXCLUDEFROMCAPTURE` (visible to humans, invisible to DXGI screenshots; disable via `--no-overlay`).
6. **Zero-token Skill replay** — Save repeated workflows with durable UIA `(name, kind)` anchors instead of brittle pixel coordinates. Replay runs locally with 0 tokens (`0.3 ms` offline; `705 ms` live for a 12-step Notepad template including smooth glide & wait), and falls back to the model if the UI changes.
7. **Optional 19-provider fast-brain delegation (`desktop_do`)** — Offload multi-step errands from an expensive planner to `deepseek-flash` (auto-bypasses proxy in CN), `gemini-3.5-flash-lite`, `qwen-vl`, `ollama` (local GPU), `openai`, `claude`, `grok`, `openrouter`, and more — with streaming NDJSON execution.
8. **Ready to act + runtime guardrails** — MCP starts in **live** computer-use mode by default (pass `--dry-run` for read-only preview). Includes mouse-move kill switch, local stale-frame guard, plaintext log redaction, and optional `--guard-risky` blocking (`delete`, `alt+f4`, `type+enter`).

---

## Real-World Benchmarks

Measured on **Windows 10/11, 3440×1440 @ 175% DPI scaling, RTX 5060 Ti 16GB**:

| Component | Measured Result | Notes |
|---|---:|---|
| Frame encode (`3440×1440 → 1280×536`, `cv2 INTER_AREA`) | **3.21 ms** | Down from 37.9–46.5 ms with Pillow `LANCZOS` (~14× faster); 0 idle CPU encoding |
| Frame encode (`3440×1440 → 1024×429`, `--fast-resize`) | **0.94 ms** | ~36 KB JPEG + 160×67 diff thumbnail |
| Foreground UIA snapshot (`desktop_see`) | **19–51 ms** | Notepad: ~19 ms; CMD: 51.3 ms (capped at 120 ms timeout) |
| Pointer accuracy (175% DPI) | **0 px error** | Explicit Per-Monitor DPI awareness (`1021,796 → 1061,796 → 1021,796`) |
| `desktop_do` via `deepseek-flash` (CN direct + UIA) | **560–951 ms TTFA** | Real live Notepad run: `951 ms` (step 1), `870 ms` (step 2); 4/4 safety refusal |
| `desktop_do` via `gemini-3.5-flash-lite` (proxy) | **1.12–2.32 s** | Native `0–1000` normalized coordinates; `gemini-3.8-live` WS also supported |
| Local Skill replay (`desktop_skills`) | **0.3 ms offline / 705 ms live** | 12-step Notepad template replay (incl. 200 ms wait + smooth cursor), 0 tokens |
| Compound batch (5 windows, 39 actions) | **6.42 s / 1 call** | Incl. ~2.8 s visual pauses; `focus`/`minimize`/`maximize`/`restore` |

*Honest note on latency: Public cloud REST APIs can still experience occasional tail-latency spikes (observed 13–44 s under load). Pure-vision clicking without UIA on ultrawide monitors may drift 15–45 px on lightweight models; enable UIA whenever available, or pair with `--planner` fallback / local `ollama`.*

---

## Quick Start (30 Seconds)

### 1. Install

One-line install (no `git clone` required; PyPI / `uvx videodive` coming next):

```powershell
pip install "videodive[all] @ git+https://github.com/36412749-collab/videodive.git"
```

Or install from source for local development:

```powershell
git clone https://github.com/36412749-collab/videodive.git
cd videodive
pip install -e ".[all]"
```

Verify capture, DPI, UIA, and cursor on your desktop:

```powershell
python -m videodive --self-test --move-test --uia
```

### 2. Add to Your AI Agent (MCP)

Print ready-to-paste config for all supported clients:

```powershell
# Live computer-use control (default)
videodive mcp-config

# Optional read-only / dry-run preview
videodive mcp-config --dry-run
```

#### Antigravity / Claude Desktop / Cursor / Windsurf / Cline / OpenClaw

```json
{
  "mcpServers": {
    "videodive": {
      "command": "videodive-mcp",
      "args": [],
      "env": {
        "PYTHONUTF8": "1"
      }
    }
  }
}
```

#### OpenAI Codex (`config.toml`)

```toml
[mcp_servers.videodive]
command = "videodive-mcp"
args = []
env = { PYTHONUTF8 = "1" }
```

#### Claude Code CLI

```bash
claude mcp add videodive -- videodive-mcp
```

#### DeepSeek Harness (`cordis.patch.yml`)

```yaml
- insert:
    - id: mcp-videodive
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: videodive
        transport: stdio
        command: videodive-mcp
        args: []
        env:
          PYTHONUTF8: '1'
```

#### Local HTTP Mode (for WSL / Docker / isolated desktop agents)

```powershell
videodive-mcp --http --host 127.0.0.1 --port 8765 --token YOUR_SECRET
```

---

## MCP Tools (7 Total)

| Tool | Purpose | Token Cost |
|---|---|---|
| `desktop_status` | Mode (`dry_run_only`/`live`), desktop session, DXGI state, ready providers | Tiny |
| `desktop_windows` | List visible top-level windows (`hwnd`, `title`, `rect`, `active`) | Tiny |
| `desktop_focus` | Activate & restore a window by `hwnd` or title substring | Tiny |
| `desktop_see` | Foreground UIA controls (`ref` IDs) + `capture_id` (auto-attaches JPEG if UIA is empty) | Low (image on demand) |
| `desktop_act` | Execute batched actions (`ref` / `norm1000` / `pixel`), smart `wait`, `observe_after` | Tiny |
| `desktop_skills` | `list` / `save` / `run` / `delete` semantic UIA Skills (~50 ms, 0 tokens) | Tiny |
| `desktop_do` | Delegate a multi-step task to a cached Skill or 19-provider fast-brain | Depends on provider |

---

## Optional: Direct CLI & 19 Built-in Providers

Put API keys in `.env` (auto-loaded, git-ignored; see [`.env.example`](.env.example)) instead of typing them on screen:

```powershell
videodive --list-providers
videodive --provider deepseek --uia --task "Open Notepad and type hello videodive" --bench --live
videodive --provider ollama --model qwen3-vl:8b --planner deepseek --uia --task "..." --live
```

---

## Architecture

```mermaid
flowchart LR
    Agent["Any MCP Agent<br/>(Claude Code / Codex / Cursor / Antigravity / OpenClaw)"]
    MCP["videodive-mcp<br/>(stdio or 127.0.0.1 HTTP)"]
    UIA["Windows UIA<br/>(~19 ms, ref IDs)"]
    DXGI["Hot DXGI + cv2<br/>(3.2 ms on-demand)"]
    Act["Win32 SendInput<br/>(DPI-aware + Kill Switch + Smart Wait)"]
    Skill["Semantic Skill Store<br/>(~50 ms, 0 tokens)"]
    Fast["Optional Fast Brain<br/>(19 providers / NDJSON stream)"]

    Agent <-->|JSON-RPC 2.0| MCP
    MCP --> UIA
    MCP --> DXGI
    MCP --> Act
    MCP --> Skill
    MCP -.-> Fast
```

---

## Security

See [SECURITY.md](SECURITY.md). Never expose `--http` on a public interface without `--token`, and avoid running it unattended over sensitive workflows.

---

## About the Author

Built and maintained by **帅总 (Shuaizong)** ([@36412749-collab](https://github.com/36412749-collab)).  
- **Douyin (抖音)**: **帅总** — follow for AI agent demos, open-source releases, and AI/finance deep dives.  
- If VideoDive saves you time, please leave a **Star ⭐** — it helps more Windows developers find it!

## License

[MIT](LICENSE)
