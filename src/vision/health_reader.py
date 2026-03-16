"""
CV-based health bar reader for Tekken 7.

Captures a single screen strip containing both health bars and measures
their fill level using brightness thresholding.  Mode-agnostic: works in
Practice, Arcade, and Treasure Battle.

A background thread continuously captures the health bars so that
read_health() returns instantly (~0 ms) with the latest values.

Requirements:
  - Tekken 7 in Borderless Windowed (exclusive fullscreen blocks capture).
  - ``mss`` and ``numpy`` installed.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
import mss

logger = logging.getLogger(__name__)

# Reference health bar regions at 1920x1080 (16:9 base).
_REF_P1_BAR = (175, 48, 525, 20)
_REF_P2_BAR = (1220, 48, 525, 20)
_REF_W, _REF_H = 1920, 1080

_BRIGHTNESS_THRESHOLD = 80
_MIN_VISIBLE_RATIO = 0.15


def _detect_screen() -> tuple[int, int]:
    """Return (width, height) of the primary monitor."""
    with mss.mss() as sct:
        mon = sct.monitors[1]
        return mon["width"], mon["height"]


def _scale_bars(
    screen_w: int, screen_h: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Scale 1080p bar coords to actual screen, handling 16:9 letterbox."""
    game_w = screen_w
    game_h = int(screen_w * 9 / 16)
    if game_h > screen_h:
        game_h = screen_h
        game_w = int(screen_h * 16 / 9)

    y_offset = max(0, (screen_h - game_h) // 2)
    x_offset = max(0, (screen_w - game_w) // 2)
    sx = game_w / _REF_W
    sy = game_h / _REF_H

    def _scale(ref: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        rx, ry, rw, rh = ref
        return (
            int(rx * sx) + x_offset,
            int(ry * sy) + y_offset,
            int(rw * sx),
            max(1, int(rh * sy)),
        )

    return _scale(_REF_P1_BAR), _scale(_REF_P2_BAR)


class HealthBarReader:
    """Read player health ratios from screen-captured health bar images.

    A daemon thread captures the screen strip continuously (~30 FPS with
    mss on most systems).  ``read_health()`` returns the most recent
    result instantly without blocking.
    """

    def __init__(
        self,
        resolution: tuple[int, int] | None = None,
        p1_bar: tuple[int, int, int, int] | None = None,
        p2_bar: tuple[int, int, int, int] | None = None,
    ):
        if resolution is None:
            resolution = _detect_screen()
        self._resolution = resolution

        if p1_bar is None or p2_bar is None:
            auto_p1, auto_p2 = _scale_bars(*resolution)
            if p1_bar is None:
                p1_bar = auto_p1
            if p2_bar is None:
                p2_bar = auto_p2

        self._p1_bar = p1_bar
        self._p2_bar = p2_bar

        # Single bounding box covering both bars.
        x_min = min(p1_bar[0], p2_bar[0])
        y_min = min(p1_bar[1], p2_bar[1])
        x_max = max(p1_bar[0] + p1_bar[2], p2_bar[0] + p2_bar[2])
        y_max = max(p1_bar[1] + p1_bar[3], p2_bar[1] + p2_bar[3])
        self._strip = (x_min, y_min, x_max - x_min, y_max - y_min)

        self._p1_rel = (
            p1_bar[0] - x_min, p1_bar[1] - y_min,
            p1_bar[2], p1_bar[3],
        )
        self._p2_rel = (
            p2_bar[0] - x_min, p2_bar[1] - y_min,
            p2_bar[2], p2_bar[3],
        )

        # Shared state between background thread and main thread
        self._lock = threading.Lock()
        self._latest: tuple[float, float] | None = None
        self._latest_raw: tuple[float, float] | None = None
        self._last_ms: float = 0.0
        self._capture_fps: float = 0.0
        self._running = True

        # Rolling median filter (rejects single-frame noise from VFX/transitions)
        self._buf_size = 5
        self._p1_buf: list[float] = []
        self._p2_buf: list[float] = []

        self._thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="health-cv",
        )
        self._thread.start()

        # Wait for first successful read
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if self._latest is not None:
                break
            time.sleep(0.02)

        logger.info(
            "HealthBarReader: P1=%s P2=%s strip=%s res=%s",
            self._p1_bar, self._p2_bar, self._strip, self._resolution,
        )

    def read_health(self) -> tuple[float, float] | None:
        """Return median-filtered (p1_ratio, p2_ratio), or None."""
        with self._lock:
            return self._latest

    def read_health_raw(self) -> tuple[float, float] | None:
        """Return unfiltered latest reading (for diagnostics)."""
        with self._lock:
            return self._latest_raw

    def reset_filter(self) -> None:
        """Clear the median filter buffer (call at round start)."""
        with self._lock:
            self._p1_buf.clear()
            self._p2_buf.clear()

    @property
    def last_read_ms(self) -> float:
        """Capture time of the most recent background read (ms)."""
        return self._last_ms

    @property
    def capture_fps(self) -> float:
        """Approximate captures-per-second of the background thread."""
        return self._capture_fps

    def stop(self) -> None:
        self._running = False

    # ── Background capture loop ───────────────────────────────────────

    def _capture_loop(self) -> None:
        """Runs in a daemon thread — captures health bars continuously."""
        sct = mss.mss()
        x, y, w, h = self._strip
        monitor = {"left": x, "top": y, "width": w, "height": h}
        count = 0
        fps_t0 = time.perf_counter()

        while self._running:
            t0 = time.perf_counter()
            try:
                shot = sct.grab(monitor)
            except Exception:
                time.sleep(0.01)
                continue

            raw = np.frombuffer(shot.raw, dtype=np.uint8).reshape(h, w, 4)
            brightness = np.max(raw[:, :, :3], axis=2)

            p1_img = brightness[
                self._p1_rel[1]:self._p1_rel[1] + self._p1_rel[3],
                self._p1_rel[0]:self._p1_rel[0] + self._p1_rel[2],
            ]
            p2_img = brightness[
                self._p2_rel[1]:self._p2_rel[1] + self._p2_rel[3],
                self._p2_rel[0]:self._p2_rel[0] + self._p2_rel[2],
            ]

            p1 = self._measure_fill(p1_img, from_left=True)
            p2 = self._measure_fill(p2_img, from_left=False)

            dt = (time.perf_counter() - t0) * 1000

            if p1 is not None and p2 is not None:
                with self._lock:
                    self._latest_raw = (p1, p2)

                    # Rolling median filter: smooths out VFX/transition noise
                    self._p1_buf.append(p1)
                    self._p2_buf.append(p2)
                    if len(self._p1_buf) > self._buf_size:
                        self._p1_buf.pop(0)
                        self._p2_buf.pop(0)

                    p1_med = sorted(self._p1_buf)[len(self._p1_buf) // 2]
                    p2_med = sorted(self._p2_buf)[len(self._p2_buf) // 2]
                    self._latest = (p1_med, p2_med)
                    self._last_ms = dt

            count += 1
            elapsed = time.perf_counter() - fps_t0
            if elapsed >= 1.0:
                self._capture_fps = count / elapsed
                count = 0
                fps_t0 = time.perf_counter()

    # ── Fill measurement ──────────────────────────────────────────────

    @staticmethod
    def _measure_fill(brightness: np.ndarray, from_left: bool) -> float | None:
        total_cols = brightness.shape[1]
        if total_cols == 0:
            return None

        col_bright = np.any(brightness > _BRIGHTNESS_THRESHOLD, axis=0)
        if int(np.sum(col_bright)) < total_cols * _MIN_VISIBLE_RATIO:
            return None

        if from_left:
            gaps = np.where(~col_bright)[0]
            if len(gaps) == 0:
                filled = total_cols
            elif gaps[0] == 0:
                bright_idx = np.where(col_bright)[0]
                filled = int(bright_idx[-1]) + 1 if len(bright_idx) else 0
            else:
                filled = int(gaps[0])
        else:
            gaps = np.where(~col_bright)[0]
            if len(gaps) == 0:
                filled = total_cols
            elif gaps[-1] == total_cols - 1:
                bright_idx = np.where(col_bright)[0]
                filled = total_cols - int(bright_idx[0]) if len(bright_idx) else 0
            else:
                filled = total_cols - int(gaps[-1]) - 1

        return max(0.0, min(1.0, filled / total_cols))
