"""Comprehensive offline unit tests for videodive (no live input or network calls)."""

from __future__ import annotations

import asyncio
import ctypes
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from videodive import act, capture, cli, config, gemini, grok, mcp_server, overlay, protocol, providers, skills, uia, windows

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_frame(
    iw: int = 1280,
    ih: int = 536,
    sw: int = 3440,
    sh: int = 1440,
    sl: int = 0,
    st: int = 0,
    val: int = 10,
) -> capture.VideoFrame:
    thumb = bytes([val]) * (160 * 67)
    return capture.VideoFrame(
        jpeg=b"\xff\xd8" + bytes([val]) + b"\xff\xd9",
        image_width=iw,
        image_height=ih,
        screen_left=sl,
        screen_top=st,
        screen_width=sw,
        screen_height=sh,
        captured_at=time.monotonic(),
        thumb=thumb,
        encode_ms=1.5,
    )


class TestCapture(unittest.TestCase):
    def test_encode_frame_bgr_and_rgb(self) -> None:
        raw = np.zeros((720, 1280, 3), dtype=np.uint8)
        raw[:, :, 2] = 200
        jpeg, w, h, thumb, ms = capture.encode_frame(raw, max_edge=640, jpeg_quality=70, color="BGR", fast=True)
        self.assertEqual((w, h), (640, 360))
        self.assertGreater(len(jpeg), 100)
        self.assertGreater(len(thumb), 0)
        self.assertGreaterEqual(ms, 0.0)

        jpeg2, w2, h2, _, _ = capture.encode_frame(raw, max_edge=640, jpeg_quality=60, color="RGB", fast=False)
        self.assertEqual((w2, h2), (640, 360))
        self.assertGreater(len(jpeg2), 100)

    def test_frame_diff_and_to_screen(self) -> None:
        f1 = _make_frame(val=20)
        f2 = _make_frame(val=20)
        f3 = _make_frame(val=50)
        self.assertEqual(capture.frame_diff(f1, f2), 0.0)
        self.assertAlmostEqual(capture.frame_diff(f1, f3), 30.0)
        self.assertEqual(f1.to_screen(0, 0), (0, 0))
        self.assertEqual(f1.to_screen(1280, 536), (3440, 1440))
        self.assertEqual(f1.to_screen(-100, 9999), (0, 1440))
        self.assertEqual(f1.to_screen(-100, 9999, clamp=False)[0], -269)
        f_sec = _make_frame(sl=-1920, st=0, sw=1920, sh=1080, iw=1280, ih=720)
        self.assertEqual(f_sec.to_screen(640, 360), (-960, 540))
        # Normalized 0..1000 mapping independent of encoded image size.
        self.assertEqual(f1.to_screen(500, 500, normalized=True), (1720, 720))
        self.assertEqual(f1.to_screen(372, 934, normalized=True), (1280, 1345))
        self.assertEqual(f1.to_screen(1200, -50, normalized=True), (3440, 0))

        # Local region_diff ignores motion in an unrelated area (e.g. left-side playing video).
        arr_a = np.full((67, 160), 20, dtype=np.uint8)
        arr_b = arr_a.copy()
        arr_b[:, :80] = 200
        fa = capture.VideoFrame(b"\xff\xd8a\xff\xd9", 1280, 536, 0, 0, 3440, 1440, 0.0, thumb=arr_a.tobytes())
        fb = capture.VideoFrame(b"\xff\xd8b\xff\xd9", 1280, 536, 0, 0, 3440, 1440, 0.0, thumb=arr_b.tobytes())
        self.assertGreater(capture.frame_diff(fa, fb), 50.0)
        self.assertEqual(capture.region_diff(fa, fb, 2800, 1200), 0.0)
        self.assertGreater(capture.region_diff(fa, fb, 500, 700), 100.0)

    def test_desktop_video_on_demand_encoding_and_cache(self) -> None:
        class FakeCam:
            width = 320
            height = 180
            region = (0, 0, 320, 180)

            def __init__(self) -> None:
                self.n = 0
                self.stopped = False

            def start(self, target_fps: int = 30, video_mode: bool = True) -> None:
                pass

            def get_latest_frame(self) -> np.ndarray:
                self.n += 1
                arr = np.zeros((180, 320, 3), dtype=np.uint8)
                arr[:, :, 0] = self.n % 255
                return arr

            def stop(self) -> None:
                self.stopped = True

        fc = FakeCam()
        fake_dxcam = SimpleNamespace(create=lambda **kw: fc)
        with patch.object(capture, "dxcam", fake_dxcam):
            dv = capture.DesktopVideo(fps=60, max_edge=160)
            dv.start()
            try:
                time.sleep(0.18)
                # Background thread should NOT encode while idle.
                self.assertEqual(dv.encoded, 0)
                self.assertGreater(dv.kept, 2)
                f1 = dv.latest()
                self.assertEqual(dv.encoded, 1)
                self.assertEqual((f1.image_width, f1.image_height), (160, 90))
                # Repeated start is a no-op.
                dv.start()
                # Wait for newer frame then encode once more.
                time.sleep(0.05)
                f2 = dv.latest(min_seq=dv.seq)
                self.assertLessEqual(dv.encoded, 2)
                self.assertIsNot(f1, f2)
            finally:
                dv.stop()
        self.assertTrue(fc.stopped)

    def test_desktop_video_propagates_pump_error(self) -> None:
        class CrashCam:
            width = 160
            height = 90
            region = (0, 0, 160, 90)

            def __init__(self) -> None:
                self.n = 0

            def start(self, target_fps: int = 30, video_mode: bool = True) -> None:
                pass

            def get_latest_frame(self) -> np.ndarray:
                self.n += 1
                if self.n == 1:
                    return np.zeros((90, 160, 3), dtype=np.uint8)
                raise RuntimeError("DXGI_ERROR_ACCESS_LOST")

            def stop(self) -> None:
                pass

        fake_dxcam = SimpleNamespace(create=lambda **kw: CrashCam())
        with patch.object(capture, "dxcam", fake_dxcam):
            dv = capture.DesktopVideo(fps=60, max_edge=160)
            dv.start()
            try:
                time.sleep(0.1)
                with self.assertRaisesRegex(RuntimeError, "DXGI_ERROR_ACCESS_LOST"):
                    dv.latest()
            finally:
                dv.stop()

    def test_load_image_frame_and_static_video(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.png"
            Image.new("RGB", (800, 400), color=(30, 60, 90)).save(p)
            frame = capture.load_image_frame(p, max_edge=400, screen_width=1920, screen_height=960)
            self.assertEqual((frame.image_width, frame.image_height), (400, 200))
            sv = capture.StaticFrameVideo(frame)
            sv.start()
            got = sv.latest()
            self.assertEqual(got.jpeg, frame.jpeg)
            sv.stop()


class TestAct(unittest.TestCase):
    def test_standalone_act_sets_dpi_awareness(self) -> None:
        code = (
            f"import ctypes, sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import videodive.act; "
            "aw = ctypes.c_int(); ctypes.WinDLL('shcore').GetProcessDpiAwareness(0, ctypes.byref(aw)); "
            "print('dxcam_loaded:', 'dxcam' in sys.modules, 'aw:', aw.value)"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
        self.assertIn("dxcam_loaded: False", out)
        self.assertIn("aw: 2", out)

    def test_parse_key_chord(self) -> None:
        self.assertEqual(act.parse_key_chord("ctrl+c"), [0x11, 0x43])
        self.assertEqual(act.parse_key_chord("Alt+Tab"), [0x12, 0x09])
        self.assertEqual(act.parse_key_chord("ctrl+shift+f5"), [0x11, 0x10, 0x74])
        with self.assertRaises(ValueError):
            act.parse_key_chord("no_such_key")
        with self.assertRaises(ValueError):
            act.parse_key_chord("a+b+c+d+e")

    def test_type_text_utf16_surrogate_pair(self) -> None:
        units: list[int] = []
        with patch.object(act, "_send", side_effect=lambda ins: units.extend(i.ki.wScan for i in ins)):
            act.type_text("A😀中")
        self.assertEqual(units, [0x41, 0x41, 0xD83D, 0xD83D, 0xDE00, 0xDE00, 0x4E2D, 0x4E2D])

    def test_perform_dry_run_redaction_and_inline_coords(self) -> None:
        f = _make_frame()
        log = act.perform(
            [
                {"op": "click", "x": 100, "y": 50},
                {"op": "double_click", "button": "right", "x": 200, "y": 100},
                {"op": "type", "text": "my-secret-password"},
                {"op": "key", "key": "ctrl+v"},
                {"op": "scroll", "dy": -0.5, "x": 10, "y": 10},
                {"op": "wait", "ms": 999999},
                {"op": "mystery"},
                {"op": "done"},
                {"op": "move", "x": 1, "y": 1},
            ],
            f,
            live=False,
        )
        self.assertEqual(
            log,
            [
                "click left 269,134",
                "double_click right 538,269",
                "type (18 chars)",
                "key ctrl+v",
                "scroll -1 27,27",
                "wait 10000",
                "skip mystery",
                "done",
            ],
        )
        self.assertNotIn("secret", " ".join(log))

    def test_validate_actions_rejects_bad_inputs(self) -> None:
        f = _make_frame()
        bad_batches = [
            "not-a-list",
            ["done"],
            [{"op": "move", "y": 10}],
            [{"op": "move", "x": float("nan"), "y": 10}],
            [{"op": "move", "x": True, "y": 10}],
            [{"op": "click", "button": "side"}],
            [{"op": "click", "x": 10}],
            [{"op": "type", "text": 123}],
            [{"op": "key", "key": "invalid"}],
            [{"op": "wait", "ms": -5}],
            [{"op": "wait", "ms": 1}] * (act.MAX_ACTIONS_PER_STEP + 1),
        ]
        for batch in bad_batches:
            with self.subTest(batch=batch[:2] if isinstance(batch, list) else batch):
                with self.assertRaises(ValueError):
                    act.validate_actions(batch, f)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            act.perform([{"op": "unknown"}], f, live=True)

    def test_kill_switch_aborts_on_human_mouse_move(self) -> None:
        f = _make_frame()
        clicked = []
        with patch.object(act, "cursor_pos", return_value=(500, 500)), patch.object(
            act, "click", side_effect=lambda b="left": clicked.append(b)
        ), patch.object(act, "move_to"):
            with self.assertRaises(act.UserAbortError):
                act.perform(
                    [{"op": "click"}],
                    f,
                    live=True,
                    expected_cursor=(100, 100),
                    abort_px=35,
                )
        self.assertEqual(clicked, [])

    def test_move_to_normalization(self) -> None:
        sent: list[tuple[int, int]] = []
        with patch.object(act, "_virtual_screen", return_value=(-1920, 0, 3840, 1080)), patch.object(
            act, "_send", side_effect=lambda ins: sent.append((ins[0].mi.dx, ins[0].mi.dy))
        ):
            act.move_to(-1920, 0)
            act.move_to(1919, 1079)
        self.assertEqual(sent, [(0, 0), (65535, 65535)])


class TestGrok(unittest.TestCase):
    def test_parse_decision_edge_cases(self) -> None:
        self.assertEqual(grok.parse_decision('{"say":"ok","actions":[{"op":"done"}]}')["say"], "ok")
        self.assertEqual(grok.parse_decision('```json\n{"say":"ok","actions":[]}\n```')["say"], "ok")
        self.assertEqual(grok.parse_decision('```{"say":"single","actions":[]}```')["say"], "single")
        self.assertEqual(grok.parse_decision('{"say":"ok","actions":[]} extra {note}')["say"], "ok")
        self.assertEqual(
            grok.parse_decision([{"type": "text", "text": '{"say":"list","actions":[]}'}])["say"],
            "list",
        )
        self.assertEqual(grok.parse_decision("{}"), {"say": "", "actions": []})
        for bad in (None, "", "[1,2,3]", '{"actions": 0}', '{"actions": false}', '{"actions": ""}'):
            with self.assertRaises(ValueError):
                grok.parse_decision(bad)

    def test_grok_reuses_httpx_client(self) -> None:
        f = _make_frame()
        fake_resp = SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": '{"say":"hi","actions":[{"op":"done"}]}'}}]},
            text="",
        )
        fake_client = MagicMock()
        fake_client.post.return_value = fake_resp
        with patch.object(providers.httpx, "Client", return_value=fake_client) as client_cls:
            with grok.GrokVision(model="grok-test", api_key="dummy") as g:
                r1 = g.decide(f, "one")
                r2 = g.decide(f, "two")
        self.assertEqual(client_cls.call_count, 1)
        self.assertEqual(fake_client.post.call_count, 2)
        self.assertEqual(fake_client.close.call_count, 1)
        self.assertEqual((r1["say"], r2["say"]), ("hi", "hi"))

    def test_grok_missing_key(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            g = grok.GrokVision(model="grok-custom")
            self.assertFalse(g.ready)
            with self.assertRaisesRegex(RuntimeError, "grok-custom"):
                g.decide(_make_frame(), "x")


class TestGemini(unittest.TestCase):
    def test_interaction_kwargs_match_sdk_pydantic_models(self) -> None:
        from google.genai import interactions as im

        kw = gemini.build_interaction_kwargs(
            model="gemini-3.5-flash-lite",
            frame=_make_frame(),
            prompt="hello",
            resolution="medium",
            thinking_level="minimal",
        )
        im.ImageContent.model_validate(kw["input"][0])
        im.TextContent.model_validate(kw["input"][1])
        im.GenerationConfig.model_validate(kw["generation_config"])
        im.TextResponseFormat.model_validate(kw["response_format"])
        self.assertEqual(kw["generation_config"]["max_output_tokens"], 512)
        self.assertEqual(kw["generation_config"]["thinking_level"], "minimal")

        # Models without minimal support auto-promote to low and raise max_output_tokens to 2048.
        kw38 = gemini.build_interaction_kwargs(
            model="gemini-3.8-flash",
            frame=_make_frame(),
            prompt="hello",
            thinking_level="minimal",
        )
        self.assertEqual(kw38["generation_config"]["thinking_level"], "low")
        self.assertEqual(kw38["generation_config"]["max_output_tokens"], 2048)

    def test_live_runner_uses_v1beta_by_default(self) -> None:
        captured_kw: dict = {}
        with patch.object(gemini.genai, "Client", side_effect=lambda **kw: captured_kw.update(kw) or MagicMock()):
            runner = gemini.GeminiLiveRunner(api_key="dummy")
            runner._get_client()
        self.assertEqual(captured_kw["http_options"], {"api_version": "v1beta"})
        self.assertTrue(runner.normalized_coords)

    def test_gemini_vision_stateful_and_retry_on_stale_chain(self) -> None:
        f = _make_frame()
        calls: list[dict] = []

        def fake_create(**kw):
            calls.append(kw)
            if len(calls) == 1:
                return SimpleNamespace(id="int_1", output_text='{"say":"s1","actions":[{"op":"wait","ms":10}]}')
            if len(calls) == 2:
                raise RuntimeError("previous_interaction_id expired")
            return SimpleNamespace(id="int_2", output_text='{"say":"s2","actions":[{"op":"done"}]}')

        fake_client = SimpleNamespace(interactions=SimpleNamespace(create=fake_create), close=MagicMock())
        gv = gemini.GeminiVision(api_key="dummy", client=fake_client, max_history_turns=5)
        r1 = gv.decide(f, "task")
        r2 = gv.decide(f, "task", history=["wait 10"])
        self.assertEqual(r1["say"], "s1")
        self.assertEqual(r2["say"], "s2")
        self.assertNotIn("previous_interaction_id", calls[0])
        self.assertEqual(calls[1]["previous_interaction_id"], "int_1")
        self.assertNotIn("previous_interaction_id", calls[2])
        self.assertIn("最近动作", calls[2]["input"][1]["text"])
        gv.close()
        fake_client.close.assert_called_once()

    def test_live_config_rules(self) -> None:
        cfg_default = gemini.build_live_config(model="gemini-3.8-live", resolution="high")
        self.assertIsNone(cfg_default.thinking_config)
        self.assertEqual(cfg_default.response_modalities[0].value, "AUDIO")
        decl = cfg_default.tools[0].function_declarations[0]
        self.assertEqual(decl.name, "act_desktop")
        self.assertEqual(decl.behavior.value, "NON_BLOCKING")

        cfg_ext = gemini.build_live_config(model="gemini-3.8-live-extended-thinking", thinking_level="minimal")
        self.assertIsNotNone(cfg_ext.thinking_config)
        self.assertEqual(cfg_ext.thinking_config.thinking_level.value, "LOW")

    def test_live_runner_executes_tool_call_and_exits_on_done(self) -> None:
        sent_responses: list = []

        class FakeSession:
            async def send_realtime_input(self, **kw) -> None:
                pass

            async def send_tool_response(self, *, function_responses) -> None:
                sent_responses.extend(function_responses)

            async def receive(self):
                yield SimpleNamespace(
                    go_away=None,
                    server_content=None,
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(
                                id="tc1",
                                name="act_desktop",
                                args={"say": "ok", "actions": [{"op": "done"}]},
                            )
                        ]
                    ),
                )

        class FakeCtx:
            async def __aenter__(self):
                return FakeSession()

            async def __aexit__(self, *a):
                return False

        fake_client = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **kw: FakeCtx())))
        runner = gemini.GeminiLiveRunner(api_key="dummy", client=fake_client, push_interval=0.2)
        sv = capture.StaticFrameVideo(_make_frame())
        executed: list[tuple[int, dict]] = []

        def exec_cb(idx, frame, dec, ms):
            executed.append((idx, dec))
            return (["done"], True)

        rc = runner.run(sv, "desc", steps=3, execute_decision=exec_cb)
        self.assertEqual(rc, 0)
        self.assertEqual(len(executed), 1)
        self.assertEqual(len(sent_responses), 1)


class TestCLI(unittest.TestCase):
    def test_missing_key_checked_before_video_start(self) -> None:
        started = []

        class GuardVideo:
            def __init__(self, *a, **kw) -> None:
                pass

            def start(self) -> None:
                started.append(True)

        with patch.dict(os.environ, {}, clear=True), patch.object(cli, "DesktopVideo", GuardVideo):
            rc = cli.main(["--backend", "gemini", "--task", "hi", "--steps", "1"])
        self.assertEqual(rc, 1)
        self.assertEqual(started, [])

    def test_mock_live_forbidden_and_bad_steps(self) -> None:
        self.assertEqual(cli.main(["--backend", "mock", "--live", "--task", "hi"]), 1)
        self.assertEqual(cli.main(["--backend", "mock", "--task", "hi", "--steps", "0"]), 1)

    def test_self_test_and_task_with_offline_frame(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "in.png"
            out = Path(td) / "out"
            Image.new("RGB", (640, 320), color=(12, 34, 56)).save(img)
            with patch.object(cli, "move_to") as m_move:
                rc1 = cli.main(["--self-test", "--backend", "mock", "--frame", str(img), "--out", str(out)])
            self.assertEqual(rc1, 0)
            m_move.assert_not_called()
            self.assertTrue((out / "frame.jpg").exists())

            rc2 = cli.main(["--backend", "mock", "--frame", str(img), "--task", "check", "--bench", "--steps", "2"])
            self.assertEqual(rc2, 0)

    def test_stale_frame_guard_skips_click(self) -> None:
        frames = iter([_make_frame(val=10), _make_frame(val=90)])

        class ShiftingVideo:
            def start(self) -> None:
                pass

            def latest(self, *a, **kw):
                return next(frames)

            def stop(self) -> None:
                pass

        class OneClickVision:
            ready = True
            key_hint = ""
            last_model_ms = 5.0

            def decide(self, frame, task, *, history=None):
                return {"say": "click", "actions": [{"op": "click", "x": 100, "y": 100}]}

            def close(self) -> None:
                pass

        with patch.object(cli, "_build_video", return_value=ShiftingVideo()), patch.object(
            cli, "_build_backend", return_value=OneClickVision()
        ), patch.object(cli, "perform") as m_perf:
            rc = cli.main(["--task", "click", "--live", "--steps", "1", "--stale-diff", "8.0"])
        self.assertEqual(rc, 0)
        m_perf.assert_not_called()

    def test_user_abort_returns_2(self) -> None:
        class ClickVision:
            ready = True
            key_hint = ""
            last_model_ms = 1.0

            def decide(self, frame, task, *, history=None):
                return {"say": "click", "actions": [{"op": "click", "x": 10, "y": 10}]}

            def close(self) -> None:
                pass

        with patch.object(cli, "_build_video", return_value=capture.StaticFrameVideo(_make_frame())), patch.object(
            cli, "_build_backend", return_value=ClickVision()
        ), patch.object(cli, "perform", side_effect=act.UserAbortError("moved")):
            rc = cli.main(["--task", "click", "--live", "--steps", "1", "--no-stale-guard"])
        self.assertEqual(rc, 2)


class TestV2ProtocolProvidersAndUIA(unittest.TestCase):
    def test_streaming_parser_ndjson_and_wrapped_json(self) -> None:
        p = protocol.StreamingActionParser()
        # Split across arbitrary UTF-8 boundaries and escaped braces inside strings.
        a1 = p.feed('{"op":"click","x":10,')
        self.assertEqual(a1, [])
        a2 = p.feed('"y":20}\n{"op":"type","text":"hi {world}"}\n{"op":"done","say":"完成"}\n')
        self.assertEqual(len(a2), 3)
        self.assertEqual(a2[0], {"op": "click", "x": 10, "y": 20})
        self.assertEqual(a2[1], {"op": "type", "text": "hi {world}"})
        self.assertEqual(p.say, "完成")

        # Fallback wrapped JSON inside code fence.
        p2 = protocol.StreamingActionParser()
        got = p2.feed('```json\n{"say":"wrapped","actions":[{"op":"move","x":1,"y":2},{"op":"done"}]}\n```')
        self.assertEqual(len(got), 2)
        self.assertEqual(p2.say, "wrapped")

        # NDJSON parse_decision compatibility.
        dec = protocol.parse_decision('{"op":"click","x":5,"y":6}\n{"op":"say","text":"ok"}\n{"op":"done"}')
        self.assertEqual(dec["say"], "ok")
        self.assertEqual(len(dec["actions"]), 2)

    def test_openai_compat_sse_stream_and_direct_flag(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"content":"{\\"op\\":\\"move\\",\\"x\\":500,\\"y\\":500}\\n"}}]}',
            'data: {"choices":[{"delta":{"content":"{\\"op\\":\\"done\\",\\"say\\":\\"ok\\"}\\n"}}]}',
            'data: {"choices":[{"delta":{"content":"{\\"op\\":\\"click\\"}\\n"}}]}',
            "data: [DONE]",
        ]

        class FakeStreamResp:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def iter_lines(self):
                yield from lines

        fake_client = MagicMock()
        fake_client.stream.return_value = FakeStreamResp()
        seen: list[dict] = []

        def on_act(a: dict) -> bool:
            seen.append(a)
            return a.get("op") != "done"  # stop early before trailing click

        v = providers.OpenAICompatVision(
            model="qwen-vl-plus",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key="dummy",
            direct=True,
            client=fake_client,
        )
        res = v.decide_stream(_make_frame(), "test", on_action=on_act)
        self.assertEqual(len(seen), 2)
        self.assertEqual(res["say"], "ok")
        self.assertGreater(v.last_ttfa_ms, 0.0)

        # Verify trust_env=False when direct=True
        captured: dict = {}
        with patch.object(providers.httpx, "Client", side_effect=lambda **kw: captured.update(kw) or MagicMock()):
            v2 = providers.OpenAICompatVision(model="m", base_url="http://127.0.0.1:11434/v1", direct=True, requires_key=False)
            v2._get_client()
        self.assertIs(captured["trust_env"], False)

    def test_anthropic_sse_stream(self) -> None:
        lines = [
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"{\\"op\\":\\"click\\",\\"x\\":10,\\"y\\":20}\\n"}}',
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"{\\"op\\":\\"done\\",\\"say\\":\\"claude\\"}"}}',
            'data: {"type":"message_stop"}',
        ]

        class FakeResp:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def iter_lines(self):
                yield from lines

        fake_client = MagicMock()
        fake_client.stream.return_value = FakeResp()
        seen = []
        av = providers.AnthropicVision(api_key="dummy", client=fake_client)
        res = av.decide_stream(_make_frame(), "hi", on_action=lambda a: seen.append(a) or True)
        self.assertEqual(len(seen), 2)
        self.assertEqual(res["say"], "claude")

    def test_realtime_ws_runner_dashscope_and_openai(self) -> None:
        for mode in ("openai", "dashscope"):
            sent: list[dict] = []
            incoming = iter(
                [
                    json.dumps({"type": "response.text.delta", "delta": '{"op":"move","x":100,"y":200}\n'}),
                    json.dumps({"type": "response.text.delta", "delta": '{"op":"done","say":"ws-ok"}\n'}),
                    json.dumps({"type": "response.done"}),
                ]
            )

            class FakeWS:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, *a):
                    return False

                async def send(self, payload: str) -> None:
                    sent.append(json.loads(payload))

                async def recv(self) -> str:
                    return next(incoming)

            conn_kwargs: dict = {}

            def fake_connect(uri: str, **kw):
                conn_kwargs["uri"] = uri
                conn_kwargs.update(kw)
                return FakeWS()

            runner = providers.RealtimeWSRunner(
                model="test-rt",
                base_url="wss://example.test/v1/realtime",
                api_key="dummy",
                mode=mode,
                direct=(mode == "dashscope"),
                connect_fn=fake_connect,
            )
            executed: list[dict] = []
            rc = runner.run(
                capture.StaticFrameVideo(_make_frame()),
                "go",
                steps=5,
                execute_decision=lambda i, f, d, ms: (executed.append(d) or [d["actions"][0]["op"]], d["actions"][0]["op"] == "done"),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(executed), 2)
            self.assertEqual(conn_kwargs["proxy"], None if mode == "dashscope" else True)
            if mode == "dashscope":
                self.assertTrue(any(m.get("type") == "input_image_buffer.append" for m in sent))

    def test_gemini_decide_stream_and_chain_id(self) -> None:
        events = [
            SimpleNamespace(event_type="interaction.created", interaction=SimpleNamespace(id="i_stream_1")),
            SimpleNamespace(event_type="step.delta", delta=SimpleNamespace(type="text", text='{"op":"move","x":374,"y":933}\n')),
            SimpleNamespace(event_type="step.delta", delta=SimpleNamespace(type="text", text='{"op":"done","say":"fast"}\n')),
            SimpleNamespace(event_type="interaction.completed", interaction=SimpleNamespace(id="i_stream_1")),
        ]

        class FakeStream:
            def __iter__(self):
                return iter(events)

            def close(self):
                pass

        fake_client = SimpleNamespace(interactions=SimpleNamespace(create=lambda **kw: FakeStream()))
        gv = gemini.GeminiVision(api_key="dummy", client=fake_client, stream=True)
        seen = []
        res = gv.decide_stream(_make_frame(), "hi", on_action=lambda a: seen.append(a) or True)
        self.assertEqual(len(seen), 2)
        self.assertEqual(res["say"], "fast")
        self.assertEqual(gv.last_interaction_id, "i_stream_1")

    def test_dual_brain_escalates_on_stall_and_error(self) -> None:
        fast = MagicMock(model="fast-m", ready=True, normalized_coords=True, last_model_ms=10.0, last_ttfa_ms=5.0)
        slow = MagicMock(model="slow-m", ready=True, normalized_coords=False, last_model_ms=50.0, last_ttfa_ms=30.0)
        fast.decide_stream.return_value = {"say": "f", "actions": []}
        slow.decide_stream.return_value = {"say": "s", "actions": []}
        db = providers.DualBrainVision(fast, slow, stall_threshold=2)
        f = _make_frame()
        db.decide_stream(f, "t")
        self.assertEqual(fast.decide_stream.call_count, 1)
        db.note_frame_change(False)
        db.note_frame_change(False)
        db.decide_stream(f, "t")
        self.assertEqual(slow.decide_stream.call_count, 1)
        # Error on fast triggers immediate fallback to slow.
        fast.decide_stream.side_effect = RuntimeError("boom")
        db.decide_stream(f, "t")
        self.assertEqual(slow.decide_stream.call_count, 2)

    def test_uia_ref_resolution_and_risky_confirmation(self) -> None:
        snap = uia.UISnapshot(
            window_title="Test",
            elements=[uia.UIElement(ref=1, name="Update", kind="btn", x=1287, y=1343, rect=(1200, 1320, 1374, 1366))],
        )
        self.assertIn('[1] btn "Update"', snap.format_text())
        log = act.perform([{"op": "click", "ref": 1}], _make_frame(), live=False, ref_map=snap.ref_map)
        self.assertEqual(log, ["click left 1287,1343"])
        with self.assertRaises(ValueError):
            act.perform([{"op": "click", "ref": 99}], _make_frame(), live=False, ref_map=snap.ref_map)

        # Risky action detection and blocking when user declines.
        self.assertIsNotNone(act.is_risky_action({"op": "key", "key": "enter"}, prev_op="type"))
        self.assertIsNotNone(act.is_risky_action({"op": "key", "key": "shift+delete"}))
        self.assertIsNone(act.is_risky_action({"op": "key", "key": "enter"}, prev_op="click"))
        with patch.object(act, "cursor_pos", return_value=(100, 100)), patch.object(
            act, "type_text"
        ), patch.object(act, "key_tap") as m_key, patch("builtins.input", return_value="n"):
            rlog = act.perform(
                [{"op": "type", "text": "hi"}, {"op": "key", "key": "enter"}],
                _make_frame(),
                live=True,
                confirm_risky=True,
            )
        m_key.assert_not_called()
        self.assertEqual(rlog[1], "blocked-risky enter")

    def test_cli_list_providers_and_ollama_no_key(self) -> None:
        self.assertEqual(cli.main(["--list-providers"]), 0)
        args = cli.build_parser().parse_args(["--provider", "ollama", "--planner", "gemini", "--base-url", "http://127.0.0.1:9999/v1"])
        with patch.dict(os.environ, {"GEMINI_API_KEY": "dummy"}, clear=True):
            adapter = cli._build_backend(args)
        self.assertIsInstance(adapter, providers.DualBrainVision)
        self.assertTrue(adapter.fast.ready)
        self.assertEqual(adapter.fast.base_url, "http://127.0.0.1:9999/v1")
        self.assertIn("deepseek", providers.PRESETS)
        self.assertTrue(providers.PRESETS["deepseek"].direct)
        self.assertEqual(providers.PRESETS["deepseek"].model, "deepseek-flash")


class TestV3MCPAndSkills(unittest.TestCase):
    def test_dotenv_loader_and_mcp_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env"
            env_file.write_text('# comment\nexport FOO="bar"\nBAZ=123 # inline\nEXISTING=new\n', encoding="utf-8")
            with patch.dict(os.environ, {"EXISTING": "keep"}, clear=False):
                os.environ.pop("FOO", None)
                os.environ.pop("BAZ", None)
                loaded = config.load_dotenv([env_file])
                self.assertEqual(loaded, [env_file])
                self.assertEqual(os.environ["FOO"], "bar")
                self.assertEqual(os.environ["BAZ"], "123")
                self.assertEqual(os.environ["EXISTING"], "keep")
        cfg_json = json.loads(config.format_mcp_config("antigravity"))
        self.assertIn("videodive", cfg_json["mcpServers"])
        self.assertNotIn("--dry-run", cfg_json["mcpServers"]["videodive"]["args"])
        cfg_dry = json.loads(config.format_mcp_config("antigravity", live=False))
        self.assertIn("--dry-run", cfg_dry["mcpServers"]["videodive"]["args"])
        self.assertIn("[mcp_servers.videodive]", config.format_mcp_config("codex"))
        self.assertIn("claude mcp add", config.format_mcp_config("claude-code"))

    def test_smart_wait_exits_early_and_block_risky(self) -> None:
        checks = {"n": 0}

        def probe() -> bool:
            checks["n"] += 1
            return checks["n"] >= 2

        t0 = time.monotonic()
        with patch.object(act, "cursor_pos", return_value=(100, 100)):
            log = act.perform([{"op": "wait", "ms": 3000}], _make_frame(), live=True, wait_probe=probe)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.0)
        self.assertIn("early/3000", log[0])

        # Change once then settle: should wait for settle window instead of exiting immediately.
        seq = iter([False, True, False, False, False, False, False, False])
        t1 = time.monotonic()
        res_settle = act._smart_wait(2000, lambda: next(seq, False), settle_ms=100, max_settle_ms=300)
        dt = time.monotonic() - t1
        self.assertIn("early/2000", res_settle)
        self.assertGreaterEqual(dt, 0.25)
        self.assertLess(dt, 1.0)

        with patch.object(act, "cursor_pos", return_value=(100, 100)), patch.object(act, "type_text"):
            with self.assertRaises(act.RiskyActionError):
                act.perform(
                    [{"op": "type", "text": "hi"}, {"op": "key", "key": "enter"}],
                    _make_frame(),
                    live=True,
                    risky_mode="block",
                )

    def test_stream_say_empty_when_actions_present(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"content":"{\\"op\\":\\"key\\",\\"key\\":\\"win+r\\"}\\n"}}]}',
            "data: [DONE]",
        ]

        class FakeResp:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def iter_lines(self):
                yield from lines

        fc = MagicMock()
        fc.stream.return_value = FakeResp()
        v = providers.OpenAICompatVision(model="m", base_url="http://127.0.0.1:1/v1", api_key="k", client=fc)
        res = v.decide_stream(_make_frame(), "t", on_action=lambda a: True)
        self.assertEqual(res["say"], "")
        self.assertEqual(len(res["actions"]), 1)

    def test_skills_compile_resolve_and_store(self) -> None:
        ui1 = uia.UISnapshot(
            window_title="App",
            elements=[uia.UIElement(ref=2, name="Update", kind="btn", x=100, y=200, rect=(80, 180, 120, 220))],
        )
        compiled = skills.compile_actions_with_ui([{"op": "click", "ref": 2}], ui1)
        self.assertEqual(compiled[0]["ui_name"], "Update")
        self.assertEqual(compiled[0]["ui_kind"], "btn")
        self.assertNotIn("ref", compiled[0])

        # Later run where "Update" shifted to ref=7.
        ui2 = uia.UISnapshot(
            window_title="App",
            elements=[uia.UIElement(ref=7, name="Update", kind="btn", x=500, y=600, rect=(480, 580, 520, 620))],
        )
        resolved = skills.resolve_skill_step(compiled[0], ui2)
        self.assertEqual(resolved["ref"], 7)

        with self.assertRaises(LookupError):
            skills.resolve_skill_step(compiled[0], uia.UISnapshot())

        with tempfile.TemporaryDirectory() as td:
            store = skills.SkillStore(Path(td))
            store.save(skills.Skill(name="click-update", description="点击更新", steps=compiled))
            self.assertEqual(len(store.list()), 1)
            self.assertIsNotNone(store.match_task("点击更新"))
            self.assertTrue(store.delete("click-update"))

    def test_mcp_protocol_and_tools_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            svc = mcp_server.DesktopMCPService(
                live=False,
                video=capture.StaticFrameVideo(_make_frame()),
                skills_dir=Path(td),
            )
            handler = mcp_server.MCPProtocolHandler(svc)

            # Initialize & notification (no response) & ping & tools/list
            init = handler.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
            assert init is not None
            self.assertEqual(init["result"]["serverInfo"]["name"], "videodive")
            self.assertIsNone(handler.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
            self.assertEqual(handler.handle({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"], {})  # type: ignore[index]
            tlist = handler.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]  # type: ignore[index]
            names = {t["name"] for t in tlist}
            self.assertEqual(
                names,
                {"desktop_status", "desktop_windows", "desktop_focus", "desktop_see", "desktop_act", "desktop_skills", "desktop_do"},
            )

            # desktop_status
            st = handler.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "desktop_status", "arguments": {}}})
            st_data = json.loads(st["result"]["content"][0]["text"])  # type: ignore[index]
            self.assertEqual(st_data["mode"], "dry_run_only")

            # desktop_focus blocked in dry_run_only
            foc = handler.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "desktop_focus", "arguments": {"title": "x"}}})
            self.assertTrue(foc["result"]["isError"])  # type: ignore[index]

            # desktop_see without and with image
            fake_ui = uia.UISnapshot(
                window_title="Demo",
                elements=[uia.UIElement(ref=1, name="Save", kind="btn", x=300, y=400, rect=(280, 380, 320, 420))],
                elapsed_ms=12.0,
            )
            with patch.object(mcp_server, "capture_ui_snapshot", return_value=fake_ui):
                see1 = handler.handle({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "desktop_see", "arguments": {"include_image": False}}})
                self.assertEqual(len(see1["result"]["content"]), 1)  # type: ignore[index]
                see_meta = json.loads(see1["result"]["content"][0]["text"])  # type: ignore[index]
                cid = see_meta["capture_id"]

                see2 = handler.handle({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "desktop_see", "arguments": {"include_image": True}}})
                self.assertEqual(len(see2["result"]["content"]), 2)  # type: ignore[index]
                self.assertEqual(see2["result"]["content"][1]["type"], "image")  # type: ignore[index]

                # desktop_act using ref from capture_id (dry-run)
                act_r = handler.handle({
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {"name": "desktop_act", "arguments": {"capture_id": cid, "actions": [{"op": "click", "ref": 1}], "observe_after": "uia"}},
                })
                act_data = json.loads(act_r["result"]["content"][0]["text"])  # type: ignore[index]
                self.assertTrue(act_data["ok"])
                self.assertFalse(act_data["live"])
                self.assertEqual(act_data["log"], ["click left 300,400"])
                self.assertIn("after", act_data)

                # Save & run skill, then desktop_do hits skill_cache with 0 model calls
                handler.handle({
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "tools/call",
                    "params": {
                        "name": "desktop_skills",
                        "arguments": {"action": "save", "name": "save-doc", "description": "保存文档", "capture_id": cid, "steps": [{"op": "click", "ref": 1}]},
                    },
                })
                do_r = handler.handle({
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {"name": "desktop_do", "arguments": {"task": "保存文档"}},
                })
                do_data = json.loads(do_r["result"]["content"][0]["text"])  # type: ignore[index]
                self.assertEqual(do_data["source"], "skill_cache")
                self.assertEqual(do_data["log"], ["click left 300,400"])

            # Default service is live with guard_risky off, auto-image when UIA is empty.
            live_svc = mcp_server.DesktopMCPService(
                video=capture.StaticFrameVideo(_make_frame()),
                skills_dir=Path(td),
            )
            self.assertTrue(live_svc.live_enabled)
            self.assertFalse(live_svc.guard_risky)
            live_h = mcp_server.MCPProtocolHandler(live_svc)
            with patch.object(mcp_server, "capture_ui_snapshot", return_value=uia.UISnapshot()):
                auto_empty = live_h.handle({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "desktop_see", "arguments": {}}})
                self.assertEqual(len(auto_empty["result"]["content"]), 2)  # type: ignore[index]
                self.assertEqual(auto_empty["result"]["content"][1]["type"], "image")  # type: ignore[index]
            chrome_only_ui = uia.UISnapshot(
                window_title="ElectronApp",
                elements=[
                    uia.UIElement(ref=1, name="最小化", kind="btn", x=1, y=1, rect=(0, 0, 2, 2)),
                    uia.UIElement(ref=2, name="最大化", kind="btn", x=1, y=1, rect=(0, 0, 2, 2)),
                    uia.UIElement(ref=3, name="关闭", kind="btn", x=1, y=1, rect=(0, 0, 2, 2)),
                ],
            )
            with patch.object(mcp_server, "capture_ui_snapshot", return_value=chrome_only_ui):
                auto_chrome = live_h.handle({"jsonrpc": "2.0", "id": 111, "method": "tools/call", "params": {"name": "desktop_see", "arguments": {}}})
                self.assertEqual(len(auto_chrome["result"]["content"]), 2)  # type: ignore[index]
                self.assertEqual(auto_chrome["result"]["content"][1]["type"], "image")  # type: ignore[index]
                no_img_chrome = live_h.handle({"jsonrpc": "2.0", "id": 112, "method": "tools/call", "params": {"name": "desktop_see", "arguments": {"include_image": False}}})
                self.assertEqual(len(no_img_chrome["result"]["content"]), 1)  # type: ignore[index]
            # Noise window filtering rules.
            self.assertTrue(windows._is_noise_window("Progman", (0, 0, 3440, 1440), minimized=False, ex_style=0, cloaked=False))
            self.assertTrue(windows._is_noise_window("CEF-OSC-WIDGET", (0, 0, 3440, 1440), minimized=False, ex_style=0, cloaked=False))
            self.assertTrue(windows._is_noise_window("Chrome_WidgetWin_1", (32767, 32767, 34000, 34000), minimized=False, ex_style=0, cloaked=False))
            self.assertTrue(windows._is_noise_window("Chrome_WidgetWin_1", (0, 0, 800, 600), minimized=False, ex_style=windows.WS_EX_TOOLWINDOW, cloaked=False))
            self.assertTrue(windows._is_noise_window("ApplicationFrameWindow", (0, 0, 800, 600), minimized=False, ex_style=0, cloaked=True))
            self.assertFalse(windows._is_noise_window("Notepad", (-32000, -32000, -31800, -31900), minimized=True, ex_style=0, cloaked=False))
            self.assertFalse(windows._is_noise_window("Chrome_WidgetWin_1", (-1920, 0, 0, 1080), minimized=False, ex_style=0, cloaked=False))
            with patch.object(mcp_server, "capture_ui_snapshot", return_value=fake_ui):
                auto_ui = live_h.handle({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "desktop_see", "arguments": {}}})
                self.assertEqual(len(auto_ui["result"]["content"]), 1)  # type: ignore[index]
            with patch.object(act, "cursor_pos", return_value=(100, 100)), patch.object(act, "type_text"), patch.object(act, "key_tap") as m_enter:
                ok_act = live_h.handle({
                    "jsonrpc": "2.0",
                    "id": 13,
                    "method": "tools/call",
                    "params": {"name": "desktop_act", "arguments": {"actions": [{"op": "type", "text": "notepad"}, {"op": "key", "key": "enter"}]}},
                })
                ok_data = json.loads(ok_act["result"]["content"][0]["text"])  # type: ignore[index]
                self.assertTrue(ok_data["ok"])
                self.assertTrue(ok_data["live"])
                m_enter.assert_called_once_with("enter")

                live_svc.guard_risky = True
                blk_act = live_h.handle({
                    "jsonrpc": "2.0",
                    "id": 14,
                    "method": "tools/call",
                    "params": {"name": "desktop_act", "arguments": {"actions": [{"op": "type", "text": "notepad"}, {"op": "key", "key": "enter"}]}},
                })
                blk_data = json.loads(blk_act["result"]["content"][0]["text"])  # type: ignore[index]
                self.assertFalse(blk_data["ok"])
                self.assertTrue(blk_data["blocked_risky"])
            live_svc.close()

            # Local stale-frame guard: video playing on the left does not block clicking on the right.
            arr_a = np.full((67, 160), 20, dtype=np.uint8)
            arr_b = arr_a.copy()
            arr_b[:, :80] = 200
            fa = capture.VideoFrame(b"\xff\xd8a\xff\xd9", 1280, 536, 0, 0, 3440, 1440, 0.0, thumb=arr_a.tobytes())
            fb = capture.VideoFrame(b"\xff\xd8b\xff\xd9", 1280, 536, 0, 0, 3440, 1440, 0.0, thumb=arr_b.tobytes())

            class LivePlayingVideo:
                def __init__(self) -> None:
                    self.frames = iter([fa, fb, fb, fb, fb])

                def start(self) -> None:
                    pass

                def latest(self, *a, **kw):
                    return next(self.frames)

                def stop(self) -> None:
                    pass

            vid_svc = mcp_server.DesktopMCPService(video=LivePlayingVideo(), skills_dir=Path(td), show_overlay=False)
            vid_h = mcp_server.MCPProtocolHandler(vid_svc)
            fg_box = {"hwnd": 1001}
            cur_pt = [(100, 100)]
            with patch.object(mcp_server, "foreground_hwnd", side_effect=lambda: fg_box["hwnd"]), patch.object(
                mcp_server, "capture_ui_snapshot", return_value=uia.UISnapshot()
            ), patch.object(act, "cursor_pos", side_effect=lambda: cur_pt[0]), patch.object(
                act, "move_to", side_effect=lambda x, y: cur_pt.__setitem__(0, (x, y))
            ), patch.object(act, "click") as m_clk:
                see_v = json.loads(vid_h.handle({"jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": {"name": "desktop_see", "arguments": {"include_image": True}}})["result"]["content"][0]["text"])  # type: ignore[index]
                vcid = see_v["capture_id"]
                # Click static right side -> allowed despite huge left-side video change.
                r_right = json.loads(vid_h.handle({"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "desktop_act", "arguments": {"capture_id": vcid, "actions": [{"op": "click", "x": 850, "y": 850}]}}})["result"]["content"][0]["text"])  # type: ignore[index]
                self.assertTrue(r_right["ok"])
                self.assertEqual(m_clk.call_count, 1)
                # Click animated left side -> skipped with scope='local'.
                r_left = json.loads(vid_h.handle({"jsonrpc": "2.0", "id": 22, "method": "tools/call", "params": {"name": "desktop_act", "arguments": {"capture_id": vcid, "actions": [{"op": "click", "x": 150, "y": 500}]}}})["result"]["content"][0]["text"])  # type: ignore[index]
                self.assertFalse(r_left["ok"])
                self.assertTrue(r_left["stale_frame_skipped"])
                self.assertEqual(r_left["scope"], "local")
                # Same left click with check_stale=False -> allowed.
                r_force = json.loads(vid_h.handle({"jsonrpc": "2.0", "id": 23, "method": "tools/call", "params": {"name": "desktop_act", "arguments": {"capture_id": vcid, "check_stale": False, "actions": [{"op": "click", "x": 150, "y": 500}]}}})["result"]["content"][0]["text"])  # type: ignore[index]
                self.assertTrue(r_force["ok"])
                # Foreground window changed -> skipped with reason='foreground_changed'.
                fg_box["hwnd"] = 2002
                r_fg = json.loads(vid_h.handle({"jsonrpc": "2.0", "id": 24, "method": "tools/call", "params": {"name": "desktop_act", "arguments": {"capture_id": vcid, "actions": [{"op": "click", "x": 850, "y": 850}]}}})["result"]["content"][0]["text"])  # type: ignore[index]
                self.assertFalse(r_fg["ok"])
                self.assertEqual(r_fg["reason"], "foreground_changed")
            # desktop_focus reports ok=False when active remains False, and supports minimize + observe.
            inactive_win = windows.WindowInfo(hwnd=99, title="Demo", class_name="C", rect=(0, 0, 100, 100), active=False, minimized=False)
            with patch.object(mcp_server, "window_action", return_value=inactive_win):
                f_res = json.loads(vid_h.handle({"jsonrpc": "2.0", "id": 25, "method": "tools/call", "params": {"name": "desktop_focus", "arguments": {"hwnd": 99}}})["result"]["content"][0]["text"])  # type: ignore[index]
                self.assertFalse(f_res["ok"])
                self.assertIn("hint", f_res)
            min_win = windows.WindowInfo(hwnd=99, title="Demo", class_name="C", rect=(-32000, -32000, -31800, -31900), active=False, minimized=True)
            with patch.object(mcp_server, "window_action", return_value=min_win) as m_wa, patch.object(
                mcp_server, "capture_ui_snapshot", return_value=fake_ui
            ):
                f_min = json.loads(vid_h.handle({"jsonrpc": "2.0", "id": 26, "method": "tools/call", "params": {"name": "desktop_focus", "arguments": {"action": "minimize", "hwnd": 99, "observe": "uia", "release": True}}})["result"]["content"][0]["text"])  # type: ignore[index]
                self.assertTrue(f_min["ok"])
                self.assertIn("after", f_min)
                m_wa.assert_called_once()
                self.assertEqual(vid_svc.overlay.snapshot()["state"], "done")

            # Compound desktop_act batch with focus + move + minimize + done in a single call.
            w_events: list[tuple[str, str | None]] = []

            def fake_wa(act_name: str, *, hwnd=None, title=None, restore=True):
                w_events.append((act_name, title))
                return windows.WindowInfo(hwnd=1, title=str(title or hwnd), class_name="C", rect=(0, 0, 100, 100), active=(act_name == "focus"), minimized=(act_name == "minimize"))

            vid_svc.overlay.hide()
            cur_pt2 = [(10, 10)]
            with patch.object(mcp_server, "window_action", side_effect=fake_wa), patch.object(
                act, "cursor_pos", side_effect=lambda: cur_pt2[0]
            ), patch.object(act, "move_to", side_effect=lambda x, y: cur_pt2.__setitem__(0, (x, y))) as m_mv:
                batch_r = json.loads(vid_h.handle({
                    "jsonrpc": "2.0",
                    "id": 27,
                    "method": "tools/call",
                    "params": {
                        "name": "desktop_act",
                        "arguments": {
                            "status": "批量演示",
                            "check_stale": False,
                            "actions": [
                                {"op": "focus", "title": "AppA"},
                                {"op": "move", "x": 500, "y": 500},
                                {"op": "minimize", "title": "AppA"},
                                {"op": "done"},
                            ],
                        },
                    },
                })["result"]["content"][0]["text"])  # type: ignore[index]
                self.assertTrue(batch_r["ok"])
                self.assertEqual(w_events, [("focus", "AppA"), ("minimize", "AppA")])
                self.assertGreater(m_mv.call_count, 1)  # smooth move interpolates multiple steps
                self.assertEqual(cur_pt2[0], (1720, 720))
                self.assertEqual(vid_svc.overlay.snapshot()["state"], "done")
            vid_svc.close()

            # Smooth mouse aborts immediately when the user pulls the mouse away.
            pos_list = [(0, 0), (0, 0), (500, 500)]
            idx_box = {"i": 0}

            def fake_cp():
                v = pos_list[min(idx_box["i"], len(pos_list) - 1)]
                idx_box["i"] += 1
                return v

            with patch.object(act, "cursor_pos", side_effect=fake_cp), patch.object(act, "move_to"):
                with self.assertRaises(act.UserAbortError):
                    act.smooth_move_to(1000, 1000, duration_ms=120, abort_px=35)

            # Overlay state machine (disabled mode creates no Win32 windows).
            ov = overlay.ControlOverlay(enabled=False)
            ov.show("acting", "打开记事本", duration_s=10.0)
            self.assertEqual(ov.snapshot()["state"], "acting")
            self.assertIn("打开记事本", ov.snapshot()["text"])
            ov.show("thinking")
            self.assertEqual(ov.snapshot()["state"], "thinking")
            ov.hide()
            self.assertFalse(ov.snapshot()["visible"])
            self.assertTrue(windows._is_noise_window(overlay.OVERLAY_CLASS, (0, 0, 500, 40), minimized=False, ex_style=0, cloaked=False))

            # _raise_to_foreground attaches and detaches threads cleanly when initial SetForegroundWindow fails.
            attach_calls: list[tuple[int, int, bool]] = []
            fg_state = {"cur": 10}
            fake_u32 = MagicMock()
            fake_u32.GetWindowThreadProcessId.side_effect = lambda h, _: 100 if h == 10 else 200
            fake_u32.AttachThreadInput.side_effect = lambda a, b, f: (attach_calls.append((a, b, bool(f))) or True)
            fake_u32.SetForegroundWindow.side_effect = lambda h: fg_state.__setitem__("cur", h) if len(attach_calls) >= 2 else False
            fake_k32 = MagicMock()
            fake_k32.GetCurrentThreadId.return_value = 300
            with patch.object(windows, "user32", fake_u32), patch.object(windows, "kernel32", fake_k32), patch.object(
                windows, "foreground_hwnd", side_effect=lambda: fg_state["cur"]
            ):
                windows._raise_to_foreground(20)
            self.assertEqual(attach_calls, [(300, 100, True), (300, 200, True), (300, 200, False), (300, 100, False)])

            # Non-loopback HTTP without token must be rejected
            with self.assertRaises(RuntimeError):
                mcp_server.serve_http(svc, host="0.0.0.0", port=0, token=None)
            svc.close()

    def test_mcp_stdio_subprocess_clean_stdout(self) -> None:
        frame = REPO_ROOT / "out" / "frame.jpg"
        msgs = "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "desktop_status", "arguments": {}}}),
            ]
        ) + "\n"
        cmd = [sys.executable, "-m", "videodive", "mcp"]
        if frame.is_file():
            cmd.extend(["--frame", str(frame)])
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), input=msgs.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))
        lines = [ln for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3)  # notification yields no response
        parsed = [json.loads(ln) for ln in lines]
        self.assertEqual([p["id"] for p in parsed], [1, 2, 3])
        st = json.loads(parsed[2]["result"]["content"][0]["text"])
        self.assertEqual(st["mode"], "live")
        self.assertFalse(st["guard_risky"])

        proc_dry = subprocess.run(cmd + ["--dry-run"], cwd=str(REPO_ROOT), input=msgs.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
        self.assertEqual(proc_dry.returncode, 0)
        parsed_dry = [json.loads(ln) for ln in proc_dry.stdout.decode("utf-8").splitlines() if ln.strip()]
        st_dry = json.loads(parsed_dry[2]["result"]["content"][0]["text"])
        self.assertEqual(st_dry["mode"], "dry_run_only")




if __name__ == "__main__":
    unittest.main()
