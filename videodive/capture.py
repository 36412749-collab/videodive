"""Continuous desktop video via DXGI Desktop Duplication with on-demand encoding."""

from __future__ import annotations

import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - optional acceleration
    cv2 = None

try:
    import dxcam  # type: ignore
except ImportError:  # pragma: no cover - optional on non-Windows/offline
    dxcam = None

THUMB_MAX_EDGE = 160


@dataclass(frozen=True)
class VideoFrame:
    jpeg: bytes
    image_width: int
    image_height: int
    screen_left: int
    screen_top: int
    screen_width: int
    screen_height: int
    captured_at: float
    thumb: bytes = b""
    encode_ms: float = 0.0

    def to_screen(self, x: float, y: float, *, clamp: bool = True, normalized: bool = False) -> tuple[int, int]:
        ref_w = 1000.0 if normalized else float(self.image_width)
        ref_h = 1000.0 if normalized else float(self.image_height)
        fx, fy = float(x), float(y)
        if clamp:
            fx = max(0.0, min(ref_w, fx))
            fy = max(0.0, min(ref_h, fy))
        sx = self.screen_left + round(fx * self.screen_width / ref_w)
        sy = self.screen_top + round(fy * self.screen_height / ref_h)
        return sx, sy


def frame_diff(first: VideoFrame, second: VideoFrame) -> float:
    """Mean absolute difference (0..255) on tiny thumbnails for fast stale/idle checks."""
    if not first.thumb or not second.thumb or len(first.thumb) != len(second.thumb):
        return 255.0 if first.jpeg != second.jpeg else 0.0
    a = np.frombuffer(first.thumb, dtype=np.uint8).astype(np.int16)
    b = np.frombuffer(second.thumb, dtype=np.uint8).astype(np.int16)
    return float(np.mean(np.abs(a - b)))


def _thumb_dims(frame: VideoFrame) -> tuple[int, int] | None:
    n = len(frame.thumb)
    if n <= 0:
        return None
    for w, h in ((frame.screen_width, frame.screen_height), (frame.image_width, frame.image_height)):
        if w > 0 and h > 0:
            tw, th = _scaled_size(w, h, THUMB_MAX_EDGE)
            if tw * th == n:
                return tw, th
    return None


def region_diff(
    first: VideoFrame,
    second: VideoFrame,
    sx: int,
    sy: int,
    *,
    radius_ratio: float = 0.08,
) -> float:
    """Mean absolute difference (0..255) around screen pixel (sx, sy) using thumbnails.

    Avoids false stale-frame skips when an unrelated area (e.g. a playing video) animates.
    """
    dims = _thumb_dims(first)
    if dims is None or dims != _thumb_dims(second) or len(first.thumb) != len(second.thumb):
        return frame_diff(first, second)
    tw, th = dims
    a = np.frombuffer(first.thumb, dtype=np.uint8).reshape((th, tw))
    b = np.frombuffer(second.thumb, dtype=np.uint8).reshape((th, tw))
    tx = round((sx - first.screen_left) * tw / max(1, first.screen_width))
    ty = round((sy - first.screen_top) * th / max(1, first.screen_height))
    tx = max(0, min(tw - 1, tx))
    ty = max(0, min(th - 1, ty))
    rx = max(4, round(tw * radius_ratio))
    ry = max(3, round(th * radius_ratio))
    x0, x1 = max(0, tx - rx), min(tw, tx + rx + 1)
    y0, y1 = max(0, ty - ry), min(th, ty + ry + 1)
    patch_a = a[y0:y1, x0:x1].astype(np.int16)
    patch_b = b[y0:y1, x0:x1].astype(np.int16)
    return float(np.mean(np.abs(patch_a - patch_b)))


def _scaled_size(width: int, height: int, max_edge: int) -> tuple[int, int]:
    if max(width, height) <= max_edge:
        return width, height
    if width >= height:
        return max_edge, max(1, round(height * max_edge / width))
    return max(1, round(width * max_edge / height)), max_edge


def encode_frame(
    raw: np.ndarray,
    *,
    max_edge: int = 1280,
    jpeg_quality: int = 65,
    color: str = "BGR",
    fast: bool = False,
) -> tuple[bytes, int, int, bytes, float]:
    """Resize and JPEG-encode a raw HxWx3 frame plus a tiny grayscale thumbnail.

    Uses OpenCV when available (~1.2-3.8 ms for 3440x1440 -> 1280x536), falling
    back to Pillow when OpenCV is absent.
    """
    t0 = time.perf_counter()
    height, width = int(raw.shape[0]), int(raw.shape[1])
    out_w, out_h = _scaled_size(width, height, max_edge)
    th_w, th_h = _scaled_size(width, height, THUMB_MAX_EDGE)

    if cv2 is not None:
        interp = cv2.INTER_LINEAR if fast else cv2.INTER_AREA
        if (out_w, out_h) != (width, height):
            small = cv2.resize(raw, (out_w, out_h), interpolation=interp)
        else:
            small = raw
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR) if color.upper() == "RGB" else small
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            raise RuntimeError("OpenCV JPEG 编码失败")
        jpeg = buf.tobytes()
        gray_small = cv2.resize(bgr, (th_w, th_h), interpolation=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(gray_small, cv2.COLOR_BGR2GRAY)
        thumb = gray.tobytes()
    else:  # pragma: no cover - Pillow fallback
        rgb = raw[:, :, ::-1] if color.upper() == "BGR" else raw
        image = Image.fromarray(rgb)
        if (out_w, out_h) != (width, height):
            resample = Image.Resampling.BILINEAR if fast else Image.Resampling.LANCZOS
            image = image.resize((out_w, out_h), resample)
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=int(jpeg_quality))
        jpeg = out.getvalue()
        thumb = image.convert("L").resize((th_w, th_h), Image.Resampling.NEAREST).tobytes()

    encode_ms = (time.perf_counter() - t0) * 1000.0
    return jpeg, out_w, out_h, thumb, encode_ms


def load_image_frame(
    path: Path,
    *,
    max_edge: int | None = None,
    jpeg_quality: int = 65,
    screen_width: int = 3440,
    screen_height: int = 1440,
    fast: bool = False,
) -> VideoFrame:
    """Load an image file from disk as a VideoFrame for offline replay/benchmarking."""
    raw_bytes = path.read_bytes()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        th_w, th_h = _scaled_size(w, h, THUMB_MAX_EDGE)
        if max_edge is not None and max(w, h) > max_edge:
            jpeg, w, h, thumb, encode_ms = encode_frame(
                np.asarray(rgb),
                max_edge=max_edge,
                jpeg_quality=jpeg_quality,
                color="RGB",
                fast=fast,
            )
        else:
            if path.suffix.lower() in (".jpg", ".jpeg"):
                jpeg = raw_bytes
                encode_ms = 0.0
            else:
                buf = io.BytesIO()
                t0 = time.perf_counter()
                rgb.save(buf, format="JPEG", quality=int(jpeg_quality))
                jpeg = buf.getvalue()
                encode_ms = (time.perf_counter() - t0) * 1000.0
            thumb = rgb.convert("L").resize((th_w, th_h), Image.Resampling.NEAREST).tobytes()
    return VideoFrame(
        jpeg=jpeg,
        image_width=w,
        image_height=h,
        screen_left=0,
        screen_top=0,
        screen_width=screen_width,
        screen_height=screen_height,
        captured_at=time.monotonic(),
        thumb=thumb,
        encode_ms=encode_ms,
    )


class StaticFrameVideo:
    """Offline frame source compatible with DesktopVideo for --frame replay/testing."""

    def __init__(self, frame: VideoFrame):
        self._frame = frame
        self.samples = 1
        self.kept = 1
        self.encoded = 1 if frame.encode_ms > 0 else 0
        self.screen_left = frame.screen_left
        self.screen_top = frame.screen_top
        self.screen_width = frame.screen_width
        self.screen_height = frame.screen_height

    def start(self) -> None:
        return None

    def latest(self, wait: float = 2.0, *, stale_after: float | None = None, min_seq: int = 0) -> VideoFrame:
        self.samples += 1
        return VideoFrame(
            jpeg=self._frame.jpeg,
            image_width=self._frame.image_width,
            image_height=self._frame.image_height,
            screen_left=self._frame.screen_left,
            screen_top=self._frame.screen_top,
            screen_width=self._frame.screen_width,
            screen_height=self._frame.screen_height,
            captured_at=time.monotonic(),
            thumb=self._frame.thumb,
            encode_ms=self._frame.encode_ms,
        )

    def stop(self) -> None:
        return None


class DesktopVideo:
    """Keeps a DXGI capture running and encodes only when latest() is requested.

    The background thread only stores the latest raw numpy frame reference and
    never wastes CPU compressing unused JPEGs.
    """

    def __init__(
        self,
        fps: int = 30,
        max_edge: int = 1280,
        jpeg_quality: int = 65,
        *,
        fast_resize: bool = False,
        output_idx: int = 0,
    ):
        self.fps = max(1, int(fps))
        self.max_edge = max(64, int(max_edge))
        self.jpeg_quality = max(10, min(95, int(jpeg_quality)))
        self.fast_resize = fast_resize
        self.output_idx = output_idx
        self._color = "BGR" if cv2 is not None else "RGB"
        self._camera: Any = None
        self._cond = threading.Condition()
        self._latest_raw: np.ndarray | None = None
        self._latest_at: float = 0.0
        self._latest_seq: int = 0
        self._cached_seq: int = 0
        self._cached_frame: VideoFrame | None = None
        self._error: BaseException | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples = 0
        self.kept = 0
        self.encoded = 0
        self.screen_left = 0
        self.screen_top = 0
        self.screen_width = 0
        self.screen_height = 0

    @property
    def encoder_name(self) -> str:
        return f"cv2({'linear' if self.fast_resize else 'area'})" if cv2 is not None else "pillow"

    @property
    def seq(self) -> int:
        with self._cond:
            return self._latest_seq

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if dxcam is None:
            raise RuntimeError("未安装 dxcam，无法启动 DXGI 视频采集")
        with self._cond:
            self._latest_raw = None
            self._latest_at = 0.0
            self._latest_seq = 0
            self._cached_seq = 0
            self._cached_frame = None
            self._error = None
        self.samples = 0
        self.kept = 0
        self.encoded = 0

        try:
            camera = dxcam.create(output_idx=self.output_idx, output_color=self._color)
        except Exception as exc:
            raise RuntimeError(
                f"无法初始化 DXGI 桌面采集（output_idx={self.output_idx}）。"
                f"若在隔离桌面/锁屏/UAC 界面下，请切换到正常交互桌面后重试。原始错误: {exc}"
            ) from exc
        if camera is None:
            raise RuntimeError("DXGI 没有可用的桌面输出")

        try:
            region = getattr(camera, "region", None)
            if region:
                left, top, right, bottom = region
                self.screen_left, self.screen_top = int(left), int(top)
                self.screen_width, self.screen_height = int(right - left), int(bottom - top)
            else:
                self.screen_left = 0
                self.screen_top = 0
                self.screen_width = int(camera.width)
                self.screen_height = int(camera.height)
            camera.start(target_fps=self.fps, video_mode=True)
        except Exception:
            try:
                camera.stop()
            except Exception:
                pass
            raise

        self._camera = camera
        self._stop.clear()
        self._thread = threading.Thread(target=self._pump, name="desktop-video", daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        period = 1.0 / self.fps
        camera = self._camera
        try:
            while not self._stop.is_set() and camera is not None:
                tick = time.monotonic()
                frame = camera.get_latest_frame()
                self.samples += 1
                if frame is not None:
                    now = time.monotonic()
                    with self._cond:
                        self._latest_raw = frame
                        self._latest_at = now
                        self._latest_seq += 1
                        self.kept += 1
                        self._cond.notify_all()
                    remaining = period - (now - tick)
                    if remaining > 0.002:
                        self._stop.wait(remaining)
                else:
                    self._stop.wait(0.005)
        except BaseException as exc:
            with self._cond:
                self._error = exc
                self._cond.notify_all()

    def latest(
        self,
        wait: float = 2.0,
        *,
        stale_after: float | None = None,
        min_seq: int = 0,
    ) -> VideoFrame:
        deadline = time.monotonic() + max(0.0, float(wait))
        with self._cond:
            while True:
                if self._error is not None:
                    raise RuntimeError(f"DXGI 视频采集线程异常退出: {self._error}") from self._error
                if self._latest_raw is not None and self._latest_seq > min_seq:
                    if self._cached_frame is not None and self._cached_seq == self._latest_seq:
                        frame = self._cached_frame
                        raw = None
                        seq = self._latest_seq
                        captured_at = frame.captured_at
                    else:
                        frame = None
                        raw = self._latest_raw
                        seq = self._latest_seq
                        captured_at = self._latest_at
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("视频流还没有出新帧")
                self._cond.wait(min(0.05, remaining))

        if frame is None:
            assert raw is not None
            jpeg, out_w, out_h, thumb, encode_ms = encode_frame(
                raw,
                max_edge=self.max_edge,
                jpeg_quality=self.jpeg_quality,
                color=self._color,
                fast=self.fast_resize,
            )
            frame = VideoFrame(
                jpeg=jpeg,
                image_width=out_w,
                image_height=out_h,
                screen_left=self.screen_left,
                screen_top=self.screen_top,
                screen_width=self.screen_width,
                screen_height=self.screen_height,
                captured_at=captured_at,
                thumb=thumb,
                encode_ms=encode_ms,
            )
            with self._cond:
                if seq >= self._cached_seq:
                    self._cached_seq = seq
                    self._cached_frame = frame
                self.encoded += 1

        if stale_after is not None and (time.monotonic() - frame.captured_at) > stale_after:
            raise TimeoutError(f"视频帧已过期（>{stale_after:.2f}s）")
        return frame

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
            if not thread.is_alive():
                self._thread = None
        camera = self._camera
        if camera is not None and (self._thread is None):
            try:
                camera.stop()
            finally:
                self._camera = None
