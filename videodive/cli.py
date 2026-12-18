"""Command line for the universal, streaming desktop video agent."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable

from .act import (
    MAX_ACTIONS_PER_STEP,
    UserAbortError,
    cursor_pos,
    move_to,
    perform,
    perform_one,
    validate_action,
)
from .capture import DesktopVideo, StaticFrameVideo, VideoFrame, frame_diff, load_image_frame
from .config import format_mcp_config, load_dotenv
from .gemini import GeminiLiveRunner, GeminiVision
from .mcp_server import run_mcp_cli
from .protocol import parse_decision
from .providers import (
    PRESETS,
    AnthropicVision,
    DualBrainVision,
    OpenAICompatVision,
    RealtimeWSRunner,
    format_provider_table,
    resolve_api_key,
)
from .uia import UISnapshot, capture_ui_snapshot

POINTER_OPS = frozenset({"move", "click", "double_click", "scroll"})


class MockVision:
    """Offline mock backend for verifying the full pipeline without network or keys."""

    model = "mock"
    ready = True
    key_hint = ""
    normalized_coords = False
    last_model_ms = 0.0
    last_ttfa_ms = 0.0

    def decide(
        self,
        frame: VideoFrame,
        task: str,
        *,
        history: list[str] | None = None,
        uia_text: str = "",
    ) -> dict[str, Any]:
        return self.decide_stream(frame, task, history=history, uia_text=uia_text, on_action=None)

    def decide_stream(
        self,
        frame: VideoFrame,
        task: str,
        *,
        history: list[str] | None = None,
        uia_text: str = "",
        on_action: Callable[[dict[str, Any]], bool] | None = None,
    ) -> dict[str, Any]:
        actions = [{"op": "move", "x": 10, "y": 20}, {"op": "done"}]
        if on_action is not None:
            for act in actions:
                if on_action(act) is False:
                    break
        return {"say": "offline mock decision", "actions": actions}

    def close(self) -> None:
        return None


def _parse_screen(spec: str | None) -> tuple[int, int]:
    if not spec:
        return 3440, 1440
    parts = spec.lower().replace("×", "x").split("x")
    if len(parts) != 2:
        raise ValueError(f"无效的 --screen 格式: {spec!r}（示例: 3440x1440）")
    return max(1, int(parts[0])), max(1, int(parts[1]))


def _build_video(args: argparse.Namespace) -> Any:
    if args.frame:
        sw, sh = _parse_screen(args.screen)
        frame = load_image_frame(
            Path(args.frame),
            max_edge=args.max_edge,
            jpeg_quality=args.quality,
            screen_width=sw,
            screen_height=sh,
            fast=args.fast_resize,
        )
        return StaticFrameVideo(frame)
    return DesktopVideo(
        fps=args.fps,
        max_edge=args.max_edge,
        jpeg_quality=args.quality,
        fast_resize=args.fast_resize,
        output_idx=args.output,
    )


def _selected_provider_name(args: argparse.Namespace) -> str:
    if args.backend:
        return args.backend
    return args.provider or "gemini"


def _build_single_provider(
    name: str,
    args: argparse.Namespace,
    *,
    model_override: str | None = None,
    is_primary: bool = True,
) -> Any:
    if name not in PRESETS:
        raise ValueError(f"不支持的 provider: {name!r}（运行 --list-providers 查看全部）")
    preset = PRESETS[name]
    if preset.kind == "mock":
        return MockVision()

    model = model_override or preset.model
    base_url = (args.base_url if is_primary else None) or preset.base_url
    env_name = (args.api_key_env if is_primary else None) or preset.env_key
    api_key = resolve_api_key(None, env_name, None if (is_primary and args.api_key_env) else preset.fallback_env)
    env_hint = env_name or preset.env_key or "API_KEY"
    normalized = (
        True
        if args.coords == "norm1000"
        else False
        if args.coords == "pixel"
        else preset.normalized_coords
    )
    direct = True if args.direct else (False if args.proxy else preset.direct)
    use_stream = not args.no_stream

    if preset.kind == "gemini":
        return GeminiVision(
            model=model_override,
            api_key=api_key,
            thinking_level=args.thinking,
            resolution=args.resolution,
            stateful=not args.stateless,
            timeout=args.timeout,
            normalized_coords=normalized,
            stream=use_stream,
        )
    if preset.kind == "gemini-live":
        return GeminiLiveRunner(
            model=model_override,
            api_key=api_key,
            resolution=args.resolution,
            thinking_level=args.thinking,
            push_interval=args.push_interval,
            min_diff=args.min_diff,
            timeout=args.timeout,
            normalized_coords=normalized,
        )
    if preset.kind == "anthropic":
        return AnthropicVision(
            model=model,
            base_url=base_url,
            api_key=api_key,
            env_hint=env_hint,
            timeout=args.timeout,
            normalized_coords=normalized,
            direct=direct,
            stream=use_stream,
        )
    if preset.kind == "realtime-ws":
        return RealtimeWSRunner(
            model=model,
            base_url=base_url,
            api_key=api_key,
            env_hint=env_hint,
            mode=preset.ws_mode,
            normalized_coords=normalized,
            direct=direct,
            timeout=args.timeout,
            push_interval=args.push_interval,
            min_diff=args.min_diff,
        )
    if preset.kind == "openai":
        return OpenAICompatVision(
            model=model,
            base_url=base_url,
            api_key=api_key,
            env_hint=env_hint,
            requires_key=preset.requires_key,
            timeout=args.timeout,
            detail="low" if args.resolution == "low" else "high",
            normalized_coords=normalized,
            direct=direct,
            stream=use_stream,
        )
    raise ValueError(f"未知的 provider kind: {preset.kind!r}")


def _build_backend(args: argparse.Namespace) -> Any:
    primary_name = _selected_provider_name(args)
    primary = _build_single_provider(primary_name, args, model_override=args.model)
    if args.planner:
        if isinstance(primary, (GeminiLiveRunner, RealtimeWSRunner)):
            raise ValueError("--planner 仅支持 HTTP/流式 provider，不能与实时 WebSocket provider 混用")
        planner = _build_single_provider(args.planner, args, model_override=args.planner_model, is_primary=False)
        if isinstance(planner, (GeminiLiveRunner, RealtimeWSRunner)):
            raise ValueError("--planner 不能指定实时 WebSocket provider")
        return DualBrainVision(primary, planner, stall_threshold=args.stall_steps)
    return primary


def _has_pointer_action(actions: list[dict[str, Any]]) -> bool:
    return any(isinstance(a, dict) and str(a.get("op", "")).lower() in POINTER_OPS for a in actions)


def self_test(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    video = _build_video(args)
    video.start()
    try:
        first = video.latest()
        if isinstance(video, DesktopVideo):
            time.sleep(0.25)
        second = video.latest()
    finally:
        video.stop()

    out_dir.mkdir(parents=True, exist_ok=True)
    frame_path = out_dir / "frame.jpg"
    frame_path.write_bytes(second.jpeg)
    changed = first.jpeg != second.jpeg
    diff = frame_diff(first, second)
    enc = getattr(video, "encoder_name", "static")
    encoded = getattr(video, "encoded", 0)
    print(
        f"video encoder={enc} kept={video.kept} samples={video.samples} encoded={encoded} "
        f"screen={second.screen_width}x{second.screen_height} "
        f"image={second.image_width}x{second.image_height} "
        f"jpeg={len(second.jpeg)} encode_ms={second.encode_ms:.2f} "
        f"changed={changed} diff={diff:.2f}"
    )
    print(f"saved {frame_path}")

    if args.uia:
        snap = capture_ui_snapshot(max_elements=args.uia_max, timeout_ms=args.uia_timeout)
        print(f"uia title={snap.window_title!r} elements={len(snap.elements)} elapsed_ms={snap.elapsed_ms:.1f}")

    sample = parse_decision(
        '{"say":"dry","actions":[{"op":"click","x":10,"y":20},{"op":"type","text":"hi😀"},{"op":"key","key":"ctrl+c"},{"op":"done"}]}'
    )
    mapped = second.to_screen(10, 20)
    print(f"map 10,20 -> {mapped[0]},{mapped[1]}")
    print("dry-run " + " | ".join(perform(sample["actions"], second, live=False)))

    if args.move_test or args.live:
        origin = cursor_pos()
        delta = -40 if origin[0] + 40 >= second.screen_width - 2 else 40
        try:
            move_to(origin[0] + delta, origin[1])
            time.sleep(0.1)
            shifted = cursor_pos()
        finally:
            move_to(*origin)
            time.sleep(0.05)
        restored = cursor_pos()
        moved = abs(shifted[0] - origin[0]) >= 20
        back = abs(restored[0] - origin[0]) <= 5 and abs(restored[1] - origin[1]) <= 5
        print(f"cursor {origin} -> {shifted} -> {restored} moved={moved} restored={back}")
        if not moved or not back:
            return 1
    else:
        print("cursor test skipped (dry-run default; pass --move-test to verify pointer movement)")

    pname = _selected_provider_name(args)
    preset = PRESETS[pname]
    if preset.kind not in ("gemini-live", "realtime-ws"):
        adapter = _build_backend(args)
        try:
            if adapter.ready and (pname == "mock" or args.probe_api):
                decision = adapter.decide(second, "只描述画面里最显眼的窗口。不要点击，actions 只返回 done。")
                print(f"{pname} ({adapter.model}) {adapter.last_model_ms:.0f}ms say:", decision.get("say"))
                print(f"{pname} actions:", decision.get("actions"))
            elif not adapter.ready:
                print(f"{pname} key missing: capture and dry-run tested, vision call skipped ({adapter.key_hint})")
            else:
                print(f"{pname} ready ({adapter.model}); pass --probe-api to send a frame during self-test")
        finally:
            adapter.close()
    return 0


def run_task(args: argparse.Namespace) -> int:
    if args.steps < 1:
        print("error: --steps must be >= 1", file=sys.stderr)
        return 1
    pname = _selected_provider_name(args)
    if pname == "mock" and args.live:
        print("error: mock cannot be used with --live", file=sys.stderr)
        return 1

    adapter = _build_backend(args)
    if not adapter.ready:
        print(adapter.key_hint, file=sys.stderr)
        return 1

    video = _build_video(args)
    is_static = isinstance(video, StaticFrameVideo)
    cursor_state: dict[str, Any] = {}
    stale_diff = 0.0 if (args.no_stale_guard or is_static) else float(args.stale_diff)
    history: list[str] = []

    def is_stale(ref_frame: VideoFrame) -> float:
        if not args.live or stale_diff <= 0:
            return 0.0
        try:
            now_frame = video.latest(wait=0.15)
            return frame_diff(ref_frame, now_frame)
        except TimeoutError:
            return 0.0

    def execute_decision(
        index: int,
        ref_frame: VideoFrame,
        decision: dict[str, Any],
        model_ms: float,
        cap_ms: float = 0.0,
        ref_map: dict[int, tuple[int, int]] | None = None,
        uia_ms: float = 0.0,
    ) -> tuple[list[str], bool]:
        say = decision.get("say", "")
        actions = decision.get("actions") or []
        if _has_pointer_action(actions):
            drift = is_stale(ref_frame)
            if drift >= stale_diff > 0:
                print(f"[{index}] {say}")
                print(f"  stale-frame-skipped (diff={drift:.1f} >= {stale_diff:.1f})")
                history.append("skip(stale)")
                return ["stale-frame-skipped"], False

        normalized = bool(getattr(adapter, "normalized_coords", False))
        t_act = time.perf_counter()
        log = perform(
            actions,
            ref_frame,
            live=args.live,
            normalized=normalized,
            ref_map=ref_map,
            expected_cursor=cursor_state.get("cursor"),
            abort_px=args.abort_px,
            step_delay_ms=args.step_delay_ms,
            confirm_risky=args.confirm_risky,
            state=cursor_state,
        )
        act_ms = (time.perf_counter() - t_act) * 1000.0
        print(f"[{index}] {say}")
        if log:
            print("  " + " | ".join(log))
        if args.bench:
            total_ms = cap_ms + uia_ms + model_ms + act_ms
            ttfa = getattr(adapter, "last_ttfa_ms", model_ms) or model_ms
            uia_part = f" uia={uia_ms:.1f}ms" if uia_ms > 0 else ""
            print(
                f"  [bench] cap={cap_ms:.1f}ms enc={ref_frame.encode_ms:.1f}ms{uia_part} "
                f"ttfa={ttfa:.0f}ms model={model_ms:.0f}ms act={act_ms:.1f}ms total={total_ms:.0f}ms "
                f"bytes={len(ref_frame.jpeg)} img={ref_frame.image_width}x{ref_frame.image_height}"
            )
        history.append(" -> ".join(log) if log else "noop")
        return log, ("done" in log)

    video.start()
    try:
        if isinstance(adapter, (GeminiLiveRunner, RealtimeWSRunner)):
            return adapter.run(
                video,
                args.task,
                steps=args.steps,
                execute_decision=lambda i, f, d, ms: execute_decision(i, f, d, ms, 0.0),
            )

        use_stream = (not args.no_stream) and callable(getattr(adapter, "decide_stream", None))
        try:
            last_seq = 0
            prev_frame: VideoFrame | None = None
            for index in range(args.steps):
                t_cap = time.perf_counter()
                if isinstance(video, DesktopVideo) and index > 0 and args.live:
                    try:
                        frame = video.latest(wait=0.5, min_seq=last_seq)
                    except TimeoutError:
                        frame = video.latest(wait=1.0)
                    last_seq = video.seq
                else:
                    frame = video.latest()
                    if isinstance(video, DesktopVideo):
                        last_seq = video.seq
                cap_ms = (time.perf_counter() - t_cap) * 1000.0

                if prev_frame is not None and isinstance(adapter, DualBrainVision):
                    adapter.note_frame_change(frame_diff(prev_frame, frame) >= 0.3)
                prev_frame = frame

                ui_snap = UISnapshot()
                if args.uia:
                    ui_snap = capture_ui_snapshot(max_elements=args.uia_max, timeout_ms=args.uia_timeout)
                uia_text = ui_snap.format_text()
                ref_map = ui_snap.ref_map

                if use_stream:
                    step_log: list[str] = []
                    stale_checked = False
                    aborted_stale = False
                    is_done = False
                    act_ms_total = 0.0
                    if args.live and "cursor" not in cursor_state and args.abort_px > 0:
                        cursor_state["cursor"] = cursor_pos()

                    wait_ref = [frame]

                    def _wait_probe() -> bool:
                        if not isinstance(video, DesktopVideo):
                            return False
                        try:
                            cur = video.latest(wait=0.02)
                        except Exception:
                            return False
                        if frame_diff(wait_ref[0], cur) >= 1.5:
                            wait_ref[0] = cur
                            return True
                        return False

                    def on_action(raw_action: dict[str, Any]) -> bool:
                        nonlocal stale_checked, aborted_stale, is_done, act_ms_total
                        if len(step_log) >= MAX_ACTIONS_PER_STEP:
                            return False
                        normalized = bool(getattr(adapter, "normalized_coords", False))
                        try:
                            item = validate_action(
                                raw_action,
                                frame,
                                idx=len(step_log),
                                normalized=normalized,
                                ref_map=ref_map,
                            )
                        except ValueError as exc:
                            print(f"  [warn] skipped invalid streamed action: {exc}")
                            return True
                        if item["op"] == "skip":
                            if args.live:
                                print(f"  [warn] skipped unknown action and stopped turn: {item['raw_op']}")
                                return False
                            step_log.append(f"skip {item['raw_op']}")
                            return True
                        if item["op"] in POINTER_OPS and not stale_checked:
                            stale_checked = True
                            drift = is_stale(frame)
                            if drift >= stale_diff > 0:
                                step_log.append(f"stale-frame-skipped (diff={drift:.1f})")
                                aborted_stale = True
                                return False
                        if item["op"] == "wait" and isinstance(video, DesktopVideo):
                            try:
                                wait_ref[0] = video.latest(wait=0.02)
                            except Exception:
                                pass
                        t_a = time.perf_counter()
                        entry, new_tracked = perform_one(
                            item,
                            live=args.live,
                            tracked=cursor_state.get("cursor"),
                            abort_px=args.abort_px,
                            prev_op=cursor_state.get("prev_op"),
                            confirm_risky=args.confirm_risky,
                            wait_probe=_wait_probe if args.live else None,
                        )
                        act_ms_total += (time.perf_counter() - t_a) * 1000.0
                        if new_tracked is not None:
                            cursor_state["cursor"] = new_tracked
                        cursor_state["prev_op"] = item["op"]
                        step_log.append(entry)
                        if item["op"] == "done":
                            is_done = True
                            return False
                        if args.live and args.step_delay_ms > 0:
                            time.sleep(args.step_delay_ms / 1000.0)
                        return True

                    decision = adapter.decide_stream(
                        frame,
                        args.task,
                        history=history,
                        uia_text=uia_text,
                        on_action=on_action,
                    )
                    say = decision.get("say", "")
                    print(f"[{index}] {say}".rstrip())
                    if step_log:
                        print("  " + " | ".join(step_log))
                    if args.bench:
                        raw_model_ms = float(getattr(adapter, "last_model_ms", 0.0))
                        net_model_ms = max(0.0, raw_model_ms - act_ms_total)
                        ttfa = getattr(adapter, "last_ttfa_ms", raw_model_ms) or raw_model_ms
                        total_ms = cap_ms + ui_snap.elapsed_ms + raw_model_ms
                        uia_part = f" uia={ui_snap.elapsed_ms:.1f}ms" if ui_snap.elapsed_ms > 0 else ""
                        print(
                            f"  [bench] cap={cap_ms:.1f}ms enc={frame.encode_ms:.1f}ms{uia_part} "
                            f"ttfa={ttfa:.0f}ms model={net_model_ms:.0f}ms act={act_ms_total:.1f}ms total={total_ms:.0f}ms "
                            f"bytes={len(frame.jpeg)} img={frame.image_width}x{frame.image_height}"
                        )
                    history.append(" -> ".join(step_log) if step_log else "noop")
                    if aborted_stale:
                        continue
                    if is_done:
                        return 0
                else:
                    if uia_text:
                        decision = adapter.decide(frame, args.task, history=history, uia_text=uia_text)
                    else:
                        decision = adapter.decide(frame, args.task, history=history)
                    _, is_done = execute_decision(
                        index,
                        frame,
                        decision,
                        adapter.last_model_ms,
                        cap_ms,
                        ref_map=ref_map,
                        uia_ms=ui_snap.elapsed_ms,
                    )
                    if is_done:
                        return 0

                if not is_static and args.interval > 0 and index + 1 < args.steps:
                    time.sleep(args.interval)
            print(f"[info] reached step limit ({args.steps}) without done.")
        finally:
            close_fn = getattr(adapter, "close", None)
            if callable(close_fn):
                close_fn()
    except UserAbortError as exc:
        print(f"[abort] {exc}", file=sys.stderr)
        return 2
    finally:
        video.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    provider_names = tuple(PRESETS.keys())
    parser = argparse.ArgumentParser(
        description="Universal, low-latency desktop video agent (streaming HTTP, WebSocket Realtime, UIA).",
    )
    parser.add_argument("--list-providers", action="store_true", help="List all built-in model provider presets.")
    parser.add_argument("--self-test", action="store_true", help="Run capture/encode/dry-run diagnostics.")
    parser.add_argument("--move-test", action="store_true", help="Allow small cursor shift check during --self-test.")
    parser.add_argument("--probe-api", action="store_true", help="Also upload one frame during --self-test if key is set.")
    parser.add_argument("--task", default="", help="Task instruction for the agent.")
    parser.add_argument("--live", action="store_true", help="Actually move the pointer and type. Default is dry-run.")
    parser.add_argument("--steps", type=int, default=5, help="Maximum decision steps (default: 5).")
    parser.add_argument("--provider", choices=provider_names, default=None, help="Model provider preset (default: gemini).")
    parser.add_argument("--backend", choices=provider_names, default=None, help="Alias for --provider.")
    parser.add_argument("--model", default=None, help="Override model ID.")
    parser.add_argument("--base-url", default=None, help="Override HTTP/WS base URL (for custom gateways or proxies).")
    parser.add_argument("--api-key-env", default=None, help="Override environment variable name holding the API key.")
    parser.add_argument("--direct", action="store_true", help="Bypass HTTP_PROXY/HTTPS_PROXY.")
    parser.add_argument("--proxy", action="store_true", help="Force using system proxy even for CN/local presets.")
    parser.add_argument("--planner", choices=provider_names, default=None, help="Optional stronger model used on stalls/errors.")
    parser.add_argument("--planner-model", default=None, help="Override model ID for --planner.")
    parser.add_argument("--stall-steps", type=int, default=2, help="Static-frame steps before escalating to --planner.")
    parser.add_argument("--no-stream", action="store_true", help="Disable NDJSON stream-and-act (wait for full JSON).")
    parser.add_argument("--uia", action="store_true", help="Attach foreground Windows UI Automation controls for exact ref clicking.")
    parser.add_argument("--uia-max", type=int, default=45, help="Max UIA controls to include (default: 45).")
    parser.add_argument("--uia-timeout", type=int, default=120, help="UIA snapshot timeout budget in ms (default: 120).")
    parser.add_argument("--confirm-risky", action="store_true", help="Prompt before live delete/alt+f4/type+enter.")
    parser.add_argument(
        "--thinking",
        choices=("minimal", "low", "medium", "high", "none"),
        default="minimal",
        help="Thinking level for Gemini Interactions API (default: minimal; auto-promoted when unsupported).",
    )
    parser.add_argument(
        "--resolution",
        choices=("low", "medium", "high"),
        default="medium",
        help="Vision media resolution (default: medium; use high for tiny text).",
    )
    parser.add_argument(
        "--coords",
        choices=("auto", "norm1000", "pixel"),
        default="auto",
        help="Coordinate space: auto (per-provider default), norm1000, or pixel.",
    )
    parser.add_argument("--stateless", action="store_true", help="Disable previous_interaction_id chaining on Gemini.")
    parser.add_argument("--fps", type=int, default=30, help="DXGI capture target FPS (default: 30; on-demand encoded).")
    parser.add_argument("--max-edge", type=int, default=1280, help="Max encoded image edge in px (default: 1280).")
    parser.add_argument("--quality", type=int, default=65, help="JPEG quality 10..95 (default: 65).")
    parser.add_argument("--fast-resize", action="store_true", help="Use INTER_LINEAR resize (~1.4ms) instead of INTER_AREA (~3.2ms).")
    parser.add_argument("--output", type=int, default=0, help="DXGI monitor output index (default: 0).")
    parser.add_argument("--interval", type=float, default=0.05, help="Pause between steps in seconds (default: 0.05).")
    parser.add_argument("--step-delay-ms", type=int, default=10, help="Pause between batched live actions in ms (default: 10).")
    parser.add_argument("--push-interval", type=float, default=0.5, help="Realtime WS background frame push interval (s).")
    parser.add_argument("--min-diff", type=float, default=1.5, help="Realtime WS minimum frame diff (0..255) to push.")
    parser.add_argument("--stale-diff", type=float, default=8.0, help="Skip live pointer batch if screen changed >= threshold.")
    parser.add_argument("--no-stale-guard", action="store_true", help="Disable stale-frame check before live clicks.")
    parser.add_argument("--abort-px", type=int, default=35, help="Kill switch: abort if user moves mouse > px (0 disables).")
    parser.add_argument("--timeout", type=float, default=30.0, help="Model request / live wait timeout in seconds.")
    parser.add_argument("--frame", default=None, help="Offline image file path to replay instead of DXGI capture.")
    parser.add_argument("--screen", default="3440x1440", help="Screen WxH used with --frame (default: 3440x1440).")
    parser.add_argument("--bench", action="store_true", help="Print per-step capture/encode/ttfa/model/action latency.")
    parser.add_argument("--out", default="out", help="Output directory for --self-test frame.jpg.")
    return parser


def _configure_console_stdio() -> None:
    """避免非 UTF-8 的 Windows 控制台/管道（如 cp1252）在输出多语言文本时抛出 UnicodeEncodeError。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except (OSError, ValueError):
                pass


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # MCP-first entry: `videodive`, `videodive mcp ...`, `videodive mcp-config ...`
    if not raw_argv:
        return run_mcp_cli([])
    if raw_argv[0] == "mcp":
        return run_mcp_cli(raw_argv[1:])
    _configure_console_stdio()
    if raw_argv[0] == "mcp-config":
        cfg_parser = argparse.ArgumentParser(prog="videodive mcp-config", description="Print MCP client config snippet.")
        cfg_parser.add_argument(
            "client",
            nargs="?",
            default="all",
            choices=("all", "json", "antigravity", "claude", "claude-code", "codex", "cursor", "windsurf", "cline", "cherry", "openclaw"),
        )
        cfg_parser.add_argument("--dry-run", action="store_true", help="Emit read-only --dry-run config (no real input).")
        cfg_parser.add_argument("--live", action="store_true", help="Enable live input (default; kept for compatibility).")
        cfg_parser.add_argument("--http-url", default=None, help="Emit URL-based config for an HTTP MCP server.")
        cfg_args = cfg_parser.parse_args(raw_argv[1:])
        print(format_mcp_config(cfg_args.client, live=(not cfg_args.dry_run), http_url=cfg_args.http_url))
        return 0

    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.list_providers:
        print(format_provider_table())
        return 0
    try:
        if args.self_test:
            return self_test(args)
        if not args.task:
            parser.error("需要 --self-test、--task、--list-providers，或直接运行 `videodive mcp`")
        return run_task(args)
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
