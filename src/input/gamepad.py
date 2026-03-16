"""
Virtual Xbox 360 controller for sending inputs to Tekken 7.

Supports both single-frame actions and multi-frame macro sequences.
Requires ViGEm Bus Driver: https://github.com/nefarius/ViGEmBus/releases
"""

from __future__ import annotations

import logging
import time

try:
    import vgamepad as vg
except ImportError:
    vg = None

from .action_map import ACTIONS, NUM_ACTIONS, parse_frame, get_action_seq

logger = logging.getLogger(__name__)

DEFAULT_PRESS_DURATION = 0.05   # 50ms ≈ 3 frames at 60fps
DEFAULT_RELEASE_DELAY = 0.017   # ~1 frame gap between inputs in a sequence


class VirtualGamepad:
    """Wraps vgamepad to send discrete Tekken actions via a virtual Xbox 360 controller."""

    def __init__(
        self,
        press_duration: float = DEFAULT_PRESS_DURATION,
        release_delay: float = DEFAULT_RELEASE_DELAY,
    ):
        if vg is None:
            raise RuntimeError(
                "vgamepad not installed. Install with: pip install vgamepad\n"
                "Also install ViGEm Bus Driver: https://github.com/nefarius/ViGEmBus/releases"
            )

        self._pad = vg.VX360Gamepad()
        self._press_duration = press_duration
        self._release_delay = release_delay
        self._player_on_left = True

        self._pad.update()
        logger.info("Virtual Xbox 360 gamepad created")

    def set_side(self, player_on_left: bool) -> None:
        """Update which side the player is on (flips LEFT/RIGHT directions)."""
        self._player_on_left = player_on_left

    def execute_action(self, action_idx: int) -> None:
        """Execute a macro action: send its full input sequence frame by frame."""
        seq = get_action_seq(action_idx)
        flip = not self._player_on_left
        self._execute_sequence(seq, flip)

    def _execute_sequence(
        self, seq: tuple[tuple[str, ...], ...], flip: bool
    ) -> None:
        """Send a multi-frame input sequence to the gamepad."""
        for frame_tokens in seq:
            buttons, dpads = parse_frame(frame_tokens, flip=flip)

            self._release_all()

            if not buttons and not dpads:
                self._pad.update()
                time.sleep(self._press_duration)
                continue

            for btn in buttons:
                self._pad.press_button(button=btn)
            for d in dpads:
                self._pad.press_button(button=d)
            self._pad.update()

            time.sleep(self._press_duration)

        self._release_all()

    def press_start(self) -> None:
        """Press Start button for menu navigation."""
        self._pad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_START)
        self._pad.update()
        time.sleep(self._press_duration)
        self._release_all()

    def press_a(self) -> None:
        """Press A button for menu confirmation."""
        self._pad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
        self._pad.update()
        time.sleep(self._press_duration)
        self._release_all()

    def _release_all(self) -> None:
        self._pad.reset()
        self._pad.update()

    def close(self) -> None:
        """Release all inputs and clean up."""
        self._release_all()
        logger.info("Virtual gamepad released")
