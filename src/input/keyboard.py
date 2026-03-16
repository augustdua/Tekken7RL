"""
Send keyboard inputs to Tekken 7 using Windows SendInput API.

Since the user controls P1 via keyboard, we simulate keyboard key presses
rather than using a virtual gamepad. This avoids controller assignment issues.

Tekken 7 keyboard mapping:
    1 (LP) = U       Movement = W/A/S/D
    2 (RP) = I       P = modifier (hold P + attack = 1+2, 3+4 combos)
    3 (LK) = J
    4 (RK) = K

Requires Tekken 7 to be the foreground window (SendInput sends to focused app).
"""

from __future__ import annotations

import ctypes as ct
import logging
import time

from .action_map import Direction, TekkenButton, TekkenAction, ACTIONS, NUM_ACTIONS, ActionMap

logger = logging.getLogger(__name__)

INPUT_KEYBOARD = 1
KEYEVENTF_SCANCODE = 0x0008
KEYEVENTF_KEYUP = 0x0002

SCAN_CODES = {
    "W": 0x11, "A": 0x1E, "S": 0x1F, "D": 0x20,
    "U": 0x16, "I": 0x17, "J": 0x24, "K": 0x25,
    "P": 0x19,
    "UP": 0x48, "DOWN": 0x50, "LEFT": 0x4B, "RIGHT": 0x4D,
    "ENTER": 0x1C, "ESCAPE": 0x01,
}


class KEYBDINPUT(ct.Structure):
    _fields_ = [
        ("wVk", ct.c_ushort),
        ("wScan", ct.c_ushort),
        ("dwFlags", ct.c_ulong),
        ("time", ct.c_ulong),
        ("dwExtraInfo", ct.POINTER(ct.c_ulong)),
    ]


class INPUT(ct.Structure):
    class _INPUT(ct.Union):
        _fields_ = [("ki", KEYBDINPUT)]
    _fields_ = [
        ("type", ct.c_ulong),
        ("ii", _INPUT),
    ]


SendInput = ct.windll.user32.SendInput
SendInput.argtypes = [ct.c_uint, ct.POINTER(INPUT), ct.c_int]
SendInput.restype = ct.c_uint

BUTTON_TO_KEY: dict[TekkenButton, str] = {
    TekkenButton.LP: "U",
    TekkenButton.RP: "I",
    TekkenButton.LK: "J",
    TekkenButton.RK: "K",
    TekkenButton.RAGE_ART: "P",
}

DIRECTION_TO_KEYS: dict[Direction, tuple[str, ...]] = {
    Direction.NEUTRAL: (),
    Direction.FORWARD: ("D",),
    Direction.BACK: ("A",),
    Direction.UP: ("W",),
    Direction.DOWN: ("S",),
    Direction.DOWN_BACK: ("S", "A"),
    Direction.DOWN_FORWARD: ("S", "D"),
    Direction.UP_BACK: ("W", "A"),
    Direction.UP_FORWARD: ("W", "D"),
}

# Actions that use the P modifier (hold P + attack keys for 1+2 or 3+4 combos)
COMBO_ACTIONS = {5, 6}  # indices for LP+RP and LK+RK in action_map.ACTIONS

DEFAULT_PRESS_DURATION = 0.05


def _make_key_event(scan_code: int, key_up: bool = False) -> INPUT:
    flags = KEYEVENTF_SCANCODE
    if key_up:
        flags |= KEYEVENTF_KEYUP
    ki = KEYBDINPUT(
        wVk=0, wScan=scan_code, dwFlags=flags, time=0,
        dwExtraInfo=ct.pointer(ct.c_ulong(0)),
    )
    inp = INPUT(type=INPUT_KEYBOARD)
    inp.ii.ki = ki
    return inp


def _press_key(scan_code: int) -> None:
    inp = _make_key_event(scan_code, key_up=False)
    SendInput(1, ct.byref(inp), ct.sizeof(INPUT))


def _release_key(scan_code: int) -> None:
    inp = _make_key_event(scan_code, key_up=True)
    SendInput(1, ct.byref(inp), ct.sizeof(INPUT))


class KeyboardGamepad:
    """Sends Tekken actions as keyboard key presses via Windows SendInput."""

    def __init__(self, press_duration: float = DEFAULT_PRESS_DURATION):
        self._action_map = ActionMap(player_on_left=True)
        self._press_duration = press_duration
        self._held_keys: set[int] = set()
        logger.info("Keyboard input controller created")

    @property
    def action_map(self) -> ActionMap:
        return self._action_map

    def set_side(self, player_on_left: bool) -> None:
        self._action_map.set_side(player_on_left)

    def execute_action(self, action_idx: int) -> None:
        """Execute a discrete action via keyboard key presses."""
        action = self._action_map.get_action(action_idx)
        self._release_all()

        keys_to_press: list[int] = []

        for key_name in DIRECTION_TO_KEYS.get(action.direction, ()):
            sc = SCAN_CODES.get(key_name)
            if sc:
                keys_to_press.append(sc)

        # For multi-button combos (LP+RP, LK+RK), hold P modifier + first button
        if action_idx in COMBO_ACTIONS and len(action.buttons) > 1:
            p_sc = SCAN_CODES["P"]
            keys_to_press.append(p_sc)
            first_btn = action.buttons[0]
            key_name = BUTTON_TO_KEY.get(first_btn)
            if key_name:
                sc = SCAN_CODES.get(key_name)
                if sc:
                    keys_to_press.append(sc)
        else:
            for btn in action.buttons:
                key_name = BUTTON_TO_KEY.get(btn)
                if key_name:
                    sc = SCAN_CODES.get(key_name)
                    if sc:
                        keys_to_press.append(sc)

        if not keys_to_press:
            return

        for sc in keys_to_press:
            _press_key(sc)
            self._held_keys.add(sc)

        time.sleep(self._press_duration)
        self._release_all()

    def press_key_by_name(self, key_name: str) -> None:
        """Press and release a single key by name (for menu navigation)."""
        sc = SCAN_CODES.get(key_name)
        if sc:
            _press_key(sc)
            time.sleep(self._press_duration)
            _release_key(sc)

    def _release_all(self) -> None:
        for sc in self._held_keys:
            _release_key(sc)
        self._held_keys.clear()

    def close(self) -> None:
        self._release_all()
        logger.info("Keyboard controller released")
