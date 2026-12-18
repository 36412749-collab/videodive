<div align="center">

# VideoDive

**MCP 优先的 Windows 极速桌面「眼睛与手脚」——让任何 AI Agent 都能秒级操控电脑。**

直接接入 **Antigravity / Cursor / OpenAI Codex / DeepSeek Harness / Claude Code / Windsurf / Cline / Cherry Studio / OpenClaw**——无需 150 MB Electron，无需另开聊天框，**纯操控模式零额外 API Key**。

[English](README.md) · [简体中文](README_ZH.md)

[![CI](https://github.com/36412749-collab/videodive/actions/workflows/ci.yml/badge.svg)](https://github.com/36412749-collab/videodive/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/36412749-collab/videodive?color=orange)](https://github.com/36412749-collab/videodive/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Platform: Windows](https://img.shields.io/badge/platform-Windows%2010%2F11-0078D6.svg)](https://www.microsoft.com/windows)
[![MCP Compatible](https://img.shields.io/badge/MCP-stdio%20%2B%20HTTP-22c55e.svg)](https://modelcontextprotocol.io/)

<br/>

![VideoDive 4 家 AI 接力操控演示](docs/assets/demo-4ai.gif)

*真机实拍（已裁剪去隐私）：**Cursor（Grok 4.7）**、**OpenAI Codex（GPT-6.3）**、**DeepSeek Harness（V4-Pro）** 与 **Antigravity（Gemini 4 Neon）** 通过同一个 `videodive-mcp` 服务接力在 Windows 记事本签名。*

```bat
pip install "videodive[all] @ git+https://github.com/36412749-collab/videodive.git"
```

</div>

---

## 为什么做 VideoDive？

传统 `computer_use` 和多数桌面克隆项目都在重复同一条慢链路：全屏截图（100–300 ms）→ 上传图片 → 等模型猜坐标 → 偏 20 像素 → 傻等 → 再截图。

**VideoDive** 的设计思路：

1. **MCP 优先，不抢你的聊天框** —— 纯 Python 标准库实现 JSON-RPC 2.0 MCP Server（支持 `stdio` + 本机 `HTTP`），直接插进你已经在用的主力 AI Agent。已真机实测兼容 **Antigravity、Cursor、OpenAI Codex、DeepSeek Harness** 等主流客户端（四个 AI 可通过同一个 `videodive` MCP 接力操控桌面）。
2. **UIA 优先 + 无控件自动附图** —— `desktop_see` 先返回前台窗口的 Windows UI Automation 控件树和短编号 `ref`（真机约 **13–58 ms**），有控件时不传图片，省掉 90%+ 视觉 Token 且 0 像素误差；遇到画布/图标/游戏或 Electron 仅标题栏按钮时自动附带一帧 DXGI 截图，也可显式传 `include_image: true/false`。
3. **常驻 DXGI 热流 + 按需 OpenCV 编码** —— 后台 DXGI 常驻但**空闲时 0 编码**；3440×1440 压到 1280×536 仅 **`3.21 ms`**（`--fast-resize` 1024 px 仅 **`0.94 ms`**）。
4. **单次 60 步复合批处理 + 窗口控制 + 局部过期帧保护** —— 单次 MCP 调用可执行最多 **60** 个连续动作（内置 `focus` / `minimize` / `maximize` / `restore` / `move` / `click` / `double_click` / `type`（完整中文与 Emoji UTF-16）/ 组合键 / `scroll` / `wait` / `done`）；`wait > 250 ms` 在画面变化并稳定后**提前结束等待**；过期帧检查结合**前台切窗检测 + 点击目标周围局部对比**（一边播视频一边点聊天框不再误拦）；配合 `observe_after` 一次往返完成“做 + 看”。
5. **丝滑可见鼠标 + 点击穿透 HUD 接管提示** —— 光标默认按距离在 **`100–260 ms`** 内缓动滑行（每步检测甩鼠标急停，可用 `--instant-mouse` 切瞬移）；操控期间屏幕四周亮细发光边框、顶部显示状态胶囊（青蓝控制中 / 琥珀思考中 / 绿完成 / 红急停），采用纯 Win32 实现，**点击穿透、不抢焦点**，并启用 `WDA_EXCLUDEFROMCAPTURE`（人眼可见、DXGI 截屏不可见；可用 `--no-overlay` 关闭）。
6. **0 Token 语义技能回放** —— 把重复操作保存为语义 Skill（按 UIA `控件名 + 类型` 锚定，不依赖脆弱像素），下次本地 **~50 ms–0.7 s（含平滑鼠标）、0 费用** 回放；界面变动找不到控件时自动提示/回退大模型。
7. **可选 19 家大模型快脑委派（`desktop_do`）** —— 宿主强模型可以把跑腿任务丢给内置快脑（`deepseek-flash`、`qwen-vl`、`doubao`、`zhipu`、`kimi` **自动绕过系统代理国内直连**，同时支持 `gemini`、`ollama`、`openai`、`claude`、`grok`、`openrouter` 等）。
8. **开箱即用 + 运行时护栏** —— MCP 默认直接进入 **live 操控模式**（像 Computer Use 一样随时可调用；也可用 `--dry-run` 切只读预览）；内置甩鼠标急停（Kill Switch）、局部过期帧跳过、输入文本日志脱敏，并支持 `--guard-risky` 开启高危按键拦截（`delete` / `alt+f4` / `type+enter`）。

---

## 真机实测数据

测试环境：**Windows 10/11，3440×1440 @ 175% DPI 缩放，RTX 5060 Ti 16GB**：

| 指标 | 实测结果 | 说明 |
|---|---:|---|
| 帧编码（`3440×1440 → 1280×536`，`cv2 INTER_AREA`） | **3.21 ms** | 对比 Pillow `LANCZOS` 37.9–46.5 ms（快 ~14 倍），空闲 0 编码 |
| 帧编码（`3440×1440 → 1024×429`，`--fast-resize`） | **0.94 ms** | 约 36 KB JPEG + 160×67 差分缩略图 |
| 前台 UIA 控件树抓取 | **19–51 ms** | 记事本 ~19 ms，CMD 51.3 ms（默认 120 ms 超时上限） |
| 高分屏光标定位（175% DPI） | **0 px 误差** | 显式 Per-Monitor DPI 感知（`1021,796 → 1061,796 → 1021,796`） |
| `desktop_do` + `deepseek-flash`（国内直连 + UIA） | **560–951 ms TTFA** | 真机打开记事本并输入实测：第 1 步 `951 ms`，第 2 步 `870 ms`；安全拒答 4/4 |
| `desktop_do` + `gemini-3.5-flash-lite`（经代理） | **1.12–2.32 s** | 原生 `0–1000` 归一化坐标；同时支持 `gemini-3.8-live` WebSocket |
| 本地 Skill 回放（`desktop_skills`） | **0.3 ms 离线 / 705 ms 真机** | 12 步模板回放（含 200 ms 等待与平滑鼠标），0 Token |
| 单批复合调用（5 窗口 × 39 动作） | **6.42 秒 / 1 次调用** | 含约 2.8 秒展示停顿，支持 `focus`/`minimize`/`maximize`/`restore` |

*坦诚说明：公有云 REST 接口仍可能出现偶发排队尖峰（实测出现过 13–44 秒）；无 UIA 的纯视觉界面在超宽屏下轻模型可能有 15–45 px 抖动，优先使用 UIA 或搭配 `--planner` 兜底 / 本机 `ollama`。*

---

## 30 秒上手

### 1. 安装

一行免 `clone` 安装（后续发布 PyPI 支持 `uvx videodive`）：

```bat
pip install "videodive[all] @ git+https://github.com/36412749-collab/videodive.git"
```

或拉取源码进行本地开发安装：

```bat
git clone https://github.com/36412749-collab/videodive.git
cd videodive
pip install -e ".[all]"
```

真机自测（验证 DXGI、DPI、UIA 与光标）：

```bat
python -m videodive --self-test --move-test --uia
```

### 2. 接入你的 AI Agent（MCP）

一键打印各客户端可直接粘贴的配置：

```bat
REM 默认直接开启实时键鼠操控（推荐）
videodive mcp-config

REM 如需仅演练不操作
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

#### OpenAI Codex（`config.toml`）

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

#### DeepSeek Harness（`cordis.patch.yml`）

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

#### 本机 HTTP 模式（供 WSL / Docker / 隔离桌面 Agent 桥接）

```bat
videodive-mcp --http --host 127.0.0.1 --port 8765 --token YOUR_SECRET
```

---

## 提供的 7 个 MCP 工具

| 工具名 | 作用 | Token 开销 |
|---|---|---|
| `desktop_status` | 查看模式（`dry_run_only`/`live`）、桌面会话、DXGI 状态与可用模型 | 极低 |
| `desktop_windows` | 列出所有可见顶层窗口（`hwnd`、`title`、`rect`、`active`） | 极低 |
| `desktop_focus` | 按 `hwnd` 或标题子串一键激活/还原窗口 | 极低 |
| `desktop_see` | 获取前台 UIA 控件树（`ref` 编号）+ `capture_id`（无控件时自动附带 DXGI 截图） | 很低（按需附图） |
| `desktop_act` | 执行批量动作（`ref`/`norm1000`/`pixel`）、智能 `wait`、`observe_after` | 极低 |
| `desktop_skills` | `list`/`save`/`run`/`delete` 语义 Skill（~50 ms，0 Token） | 极低 |
| `desktop_do` | 将多步子任务委派给本地 Skill 或 19 家快脑大模型流式执行 | 取决于所选模型 |

---

## 可选：CLI 独立运行与 `.env`

将密钥写入项目根目录 `.env`（自动加载，已在 `.gitignore` 中忽略，参考 [`.env.example`](.env.example)），**不要在屏幕上明文敲密钥**：

```bat
videodive --list-providers
videodive --provider deepseek --uia --task "打开Windows记事本并输入 hello videodive，不要保存" --bench --live
videodive --provider ollama --model qwen3-vl:8b --planner deepseek --uia --task "你的任务" --live
```

---

## 安全说明

详见 [SECURITY.md](SECURITY.md)。请勿在未设置 `--token` 时将 `--http` 绑定到非本机地址，请勿在无人值守下让 Agent 操作网银/敏感账号。

---

## 关于作者

由 **帅总**（[@36412749-collab](https://github.com/36412749-collab)）开发维护。  
- **抖音号**：**帅总**（欢迎关注，看更多 AI Agent 实战、最新 AI/金融深度拆解与开源项目演示）  
- 如果 VideoDive 帮到了你，欢迎点个 **Star ⭐** 支持！

## 开源协议

[MIT](LICENSE)
