"""
Kazuya Mishima macro action map for Tekken 7 RL agent.

Each action is a sequence of gamepad frames. Single buttons are 1 frame;
strings, crouch dash moves, and full combos are multi-frame macros.
The agent picks ONE action per step; the gamepad executes the full sequence.

Button notation:
    X = LP (1)    Y = RP (2)    A = LK (3)    B = RK (4)
    Directions: RIGHT, LEFT, UP, DOWN, DOWN+RIGHT, DOWN+LEFT, UP+RIGHT, UP+LEFT
    NEUTRAL = release all
    Combined: "X+Y" = press both, ("DOWN+RIGHT", "Y") = hold d/f and press RP
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

try:
    import vgamepad as vg
    XUSB = vg.XUSB_BUTTON
except ImportError:
    XUSB = None


@dataclass(frozen=True, slots=True)
class MacroAction:
    """A named sequence of gamepad input frames."""
    name: str
    seq: tuple[tuple[str, ...], ...]  # each inner tuple = one frame of inputs


# Button string -> vgamepad constant
_BUTTON_MAP: dict[str, int] = {}
_DPAD_MAP: dict[str, int] = {}

if XUSB is not None:
    _BUTTON_MAP = {
        "X": XUSB.XUSB_GAMEPAD_X,
        "Y": XUSB.XUSB_GAMEPAD_Y,
        "A": XUSB.XUSB_GAMEPAD_A,
        "B": XUSB.XUSB_GAMEPAD_B,
        "RB": XUSB.XUSB_GAMEPAD_RIGHT_SHOULDER,
    }
    _DPAD_MAP = {
        "RIGHT": XUSB.XUSB_GAMEPAD_DPAD_RIGHT,
        "LEFT": XUSB.XUSB_GAMEPAD_DPAD_LEFT,
        "UP": XUSB.XUSB_GAMEPAD_DPAD_UP,
        "DOWN": XUSB.XUSB_GAMEPAD_DPAD_DOWN,
    }

# Directions that flip when player is on the right side
_FLIP = {"RIGHT": "LEFT", "LEFT": "RIGHT"}


def parse_frame(tokens: tuple[str, ...], flip: bool = False) -> tuple[list[int], list[int]]:
    """
    Parse a single frame's input tokens into (buttons, dpad) lists.

    Each token is either a direction ("DOWN+RIGHT"), a button ("X"),
    or a combined token ("X+Y", "X+A"). A frame tuple like
    ("DOWN+RIGHT", "Y") means hold d/f and press RP.

    Args:
        tokens: e.g. ("DOWN+RIGHT", "Y") or ("X",) or ("NEUTRAL",)
        flip: if True, swap LEFT<->RIGHT for right-side play
    """
    buttons = []
    dpads = []

    for token in tokens:
        if token == "NEUTRAL":
            continue
        parts = token.split("+")
        for part in parts:
            if flip:
                part = _FLIP.get(part, part)
            if part in _DPAD_MAP:
                dpads.append(_DPAD_MAP[part])
            elif part in _BUTTON_MAP:
                buttons.append(_BUTTON_MAP[part])

    return buttons, dpads


def _seq(*frames: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    """Helper to build a sequence of frames."""
    return frames


# fmt: off
ACTIONS: list[MacroAction] = [

    # ===================================================================
    # 0: NOTHING
    # ===================================================================
    MacroAction("nothing",              _seq(("NEUTRAL",))),

    # ===================================================================
    # 1-4: RAGE / HEAT / SPECIAL
    # ===================================================================
    MacroAction("rage_art",             _seq(("DOWN+RIGHT", "X+Y"))),                                          # d/f+1+2
    MacroAction("down_1",               _seq(("DOWN", "X"))),                                                  # d+1
    MacroAction("down_2",               _seq(("DOWN", "Y"))),                                                  # d+2
    MacroAction("down_4",               _seq(("DOWN", "B"))),                                                  # d+4

    # ===================================================================
    # 5-13: DEVIL MOVES (1+2 based)
    # ===================================================================
    MacroAction("devil_blaster",         _seq(("X+Y",))),                                                      # 1+2
    MacroAction("reverse_devil_blaster", _seq(("X+Y",), ("X+Y",))),                                            # 1+2,1+2
    MacroAction("devil_elkeid",          _seq(("RIGHT", "X+Y"))),                                               # f+1+2
    MacroAction("devil_twin_pistons",    _seq(("DOWN+RIGHT", "X"), ("Y",))),                                    # df+1,2
    MacroAction("devil_air_inferno",     _seq(("UP+RIGHT", "X+Y"))),                                            # uf+1+2
    MacroAction("devil_fist",            _seq(("RIGHT",), ("RIGHT", "X+Y"))),                                   # f,f+1+2
    MacroAction("devil_heavens_door",    _seq(("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "X+Y"), ("UP+RIGHT",))),  # f,n,d,df+1+2,uf
    MacroAction("devil_twister",         _seq(("UP",), ("X+Y",))),                                              # ss+1+2
    MacroAction("devil_sorai_zanba",     _seq(("DOWN", "X+Y"))),                                                # d+1+2

    # ===================================================================
    # 14-21: STRINGS & BASIC ATTACKS
    # ===================================================================
    MacroAction("flash_punch_112",       _seq(("X",), ("X",), ("Y",))),                                        # 1,1,2
    MacroAction("demon_slayer_122",      _seq(("X",), ("Y",), ("Y",))),                                        # 1,2,2
    MacroAction("twin_fang_1243",        _seq(("X",), ("Y",), ("B",), ("A",))),                                 # 1,2,4,3
    MacroAction("double_backfist_22",    _seq(("Y",), ("Y",))),                                                 # 2,2 — tail spin
    MacroAction("agony_spear_124",       _seq(("X",), ("Y",), ("B",))),                                         # 1,2,4
    MacroAction("roundhouse_3_4",        _seq(("A+B",))),                                                       # 3+4
    MacroAction("demon_scissors",        _seq(("A+B",), ("A+B",), ("A+B",))),                                   # hold 3+4
    MacroAction("acute_pain_1_2",        _seq(("X+Y",))),                                                       # 1+2

    # ===================================================================
    # 22-25: FORWARD MOVES (f+)
    # ===================================================================
    MacroAction("soul_thrust_f2",        _seq(("RIGHT", "Y"))),                                                 # f+2 — Power Crush
    MacroAction("oni_front_kick_f3",     _seq(("RIGHT", "A"))),                                                 # f+3
    MacroAction("right_splits_f4",       _seq(("RIGHT", "B"))),                                                 # f+4
    MacroAction("glorious_demon_f1_2",   _seq(("RIGHT", "X+Y"))),                                               # f+1+2 — Homing

    # ===================================================================
    # 26-33: DOWN-FORWARD MOVES (df+)
    # ===================================================================
    MacroAction("slicing_blade_df1_2",   _seq(("DOWN+RIGHT", "X"), ("Y",))),                                    # df+1,2
    MacroAction("slaughter_high_df1_f2", _seq(("DOWN+RIGHT", "X"), ("RIGHT", "Y"))),                            # df+1,f+2 — tail spin
    MacroAction("devastator_df12_f12",   _seq(("DOWN+RIGHT", "X+Y"), ("RIGHT", "X+Y"))),                        # df+1+2,f+1+2
    MacroAction("abolishing_fist_df2",   _seq(("DOWN+RIGHT", "Y"))),                                            # df+2
    MacroAction("impaling_knee_df3",     _seq(("DOWN+RIGHT", "A"))),                                            # df+3
    MacroAction("impaling_twin_df321",   _seq(("DOWN+RIGHT", "A"), ("Y",), ("X",))),                            # df+3,2,1
    MacroAction("tsunami_kick_df44",     _seq(("DOWN+RIGHT", "B"), ("B",))),                                    # df+4,4
    MacroAction("nejiri_uraken_d12",     _seq(("DOWN", "X+Y"))),                                                # d+1+2

    # ===================================================================
    # 34-36: DOWN-BACK MOVES (db+) — LOWS
    # ===================================================================
    MacroAction("lion_slayer_db3",       _seq(("DOWN+LEFT", "A"))),                                             # db+3
    MacroAction("sliding_low_db4",       _seq(("DOWN+LEFT", "B"))),                                             # db+4
    MacroAction("stature_smash_db34",    _seq(("DOWN+LEFT", "A+B"))),                                           # db+3+4

    # ===================================================================
    # 37-45: BACK MOVES (b+)
    # ===================================================================
    MacroAction("sokushitsu_b12",        _seq(("LEFT", "X+Y"))),                                                # b+1+2
    MacroAction("rampaging_hook_b12",    _seq(("LEFT", "X"), ("Y",))),                                          # b+1,2 — tail spin
    MacroAction("rampaging_demon_b124",  _seq(("LEFT", "X"), ("Y",), ("B",))),                                  # b+1,2,4
    MacroAction("demons_wrath_b1212",    _seq(("LEFT", "X"), ("Y",), ("X",), ("Y",))),                          # b+1,2,1,2
    MacroAction("reign_terror_b1214",    _seq(("LEFT", "X"), ("Y",), ("X",), ("B",))),                          # b+1,2,1,4
    MacroAction("flash_tornado_b34",     _seq(("LEFT", "A+B"))),                                                # b+3+4 — tail spin, unblockable
    MacroAction("kumo_kiri_b2",          _seq(("LEFT", "Y"))),                                                  # b+2
    MacroAction("lightning_upper_b3",    _seq(("LEFT", "A"))),                                                  # b+3
    MacroAction("lightning_screw_b4",    _seq(("LEFT", "B"))),                                                  # b+4

    # ===================================================================
    # 46-47: JUMPING MOVES (uf+)
    # ===================================================================
    MacroAction("searing_edge_uf3",      _seq(("UP+RIGHT", "A"))),                                              # uf+3 — hop kick launcher
    MacroAction("triple_spin_uf4444",    _seq(("UP+RIGHT", "B"), ("B",), ("B",), ("B",))),                      # uf+4,4,4,4

    # ===================================================================
    # 48-51: DASH MOVES (f,f+)
    # ===================================================================
    MacroAction("zankyosho_ff2",         _seq(("RIGHT",), ("RIGHT", "Y"))),                                     # f,f+2
    MacroAction("left_splits_ff3",       _seq(("RIGHT",), ("RIGHT", "A"))),                                     # f,f+3
    MacroAction("steel_petal_ff4",       _seq(("RIGHT",), ("RIGHT", "B"))),                                     # f,f+4
    MacroAction("leaping_sidekick_fff3", _seq(("RIGHT",), ("RIGHT",), ("RIGHT", "A"))),                         # f,f,f+3

    # ===================================================================
    # 52-58: CROUCH DASH MOVES (f,n,d,df+) — MISHIMA CORE
    # ===================================================================
    MacroAction("mist_step",             _seq(("RIGHT",), ("NEUTRAL",))),                                        # f,n
    MacroAction("dragon_uppercut",       _seq(("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "Y"))),       # f,n,d,df+2
    MacroAction("wgf",                   _seq(("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "X"))),       # f,n,d,df+1 — safe mid
    MacroAction("ewgf",                  _seq(("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "Y"))),       # f,n,d,df+2 — BEST MOVE
    MacroAction("hell_lancer",           _seq(("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "A"))),       # f,n,d,df+3
    MacroAction("spinning_demon_hook",   _seq(("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "B"), ("X",))),  # f,n,d,df+4,1
    MacroAction("spinning_demon",        _seq(("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "B"), ("B",))),  # f,n,d,df+4,4

    # ===================================================================
    # 59-61: WHILE STANDING MOVES (ws+)
    # ===================================================================
    MacroAction("ws_twin_pistons",       _seq(("NEUTRAL", "X"), ("Y",))),                                        # ws+1,2 — launcher
    MacroAction("ws_demon_god_fist",     _seq(("NEUTRAL", "Y"))),                                                # ws+2
    MacroAction("ws_engetsusen",         _seq(("NEUTRAL", "A"))),                                                # ws+3

    # ===================================================================
    # 62-68: THROWS
    # ===================================================================
    MacroAction("hip_throw",             _seq(("X+A",))),                                                        # 1+3
    MacroAction("hip_throw_fwd",         _seq(("RIGHT", "X+A"))),                                                # f+1+3
    MacroAction("throw_2_4",             _seq(("Y+B",))),                                                        # 2+4
    MacroAction("stonehead",             _seq(("RIGHT",), ("RIGHT", "X+Y"))),                                    # f,f+1+2 — command grab
    MacroAction("ultimate_tackle",       _seq(("DOWN+LEFT", "X+Y"))),                                            # db+1+2
    MacroAction("ultimate_punch",        _seq(("X",), ("Y",), ("X",), ("Y",))),                                  # 1,2,1,2 during tackle
    MacroAction("gates_of_hell",         _seq(("DOWN",), ("DOWN+RIGHT",), ("DOWN",), ("DOWN+RIGHT", "X+Y"))),   # FC,df,d,df+1+2

    # ===================================================================
    # 69-74: SINGLE BUTTON ATTACKS
    # ===================================================================
    MacroAction("jab_1",                 _seq(("X",))),                                                          # 1
    MacroAction("jab_2",                 _seq(("Y",))),                                                          # 2
    MacroAction("kick_3",                _seq(("A",))),                                                          # 3
    MacroAction("kick_4",                _seq(("B",))),                                                          # 4
    MacroAction("df1",                   _seq(("DOWN+RIGHT", "X"))),                                             # df+1 — best poke
    MacroAction("df4",                   _seq(("DOWN+RIGHT", "B"))),                                             # df+4

    # ===================================================================
    # 75-84: MOVEMENT
    # ===================================================================
    MacroAction("forward",               _seq(("RIGHT",), ("RIGHT",), ("RIGHT",), ("RIGHT",))),
    MacroAction("back",                  _seq(("LEFT",), ("LEFT",), ("LEFT",), ("LEFT",))),
    MacroAction("crouch",                _seq(("DOWN",), ("DOWN",), ("DOWN",))),
    MacroAction("sidestep_up",           _seq(("UP",))),
    MacroAction("sidestep_down",         _seq(("DOWN",))),
    MacroAction("dash_forward",          _seq(("RIGHT",), ("RIGHT",))),
    MacroAction("backdash",              _seq(("LEFT",), ("LEFT",))),
    MacroAction("jump_forward",          _seq(("UP+RIGHT",), ("UP+RIGHT",))),
    MacroAction("jump_back",             _seq(("UP+LEFT",), ("UP+LEFT",))),
    MacroAction("jump_neutral",          _seq(("UP",), ("UP",))),

    # ===================================================================
    # 85-88: DEFENSE
    # ===================================================================
    MacroAction("block_stand",           _seq(("LEFT",), ("LEFT",), ("LEFT",), ("LEFT",), ("LEFT",), ("LEFT",))),
    MacroAction("block_crouch",          _seq(("DOWN+LEFT",), ("DOWN+LEFT",), ("DOWN+LEFT",), ("DOWN+LEFT",), ("DOWN+LEFT",), ("DOWN+LEFT",))),
    MacroAction("low_parry",             _seq(("DOWN+RIGHT",))),                                                 # df — parries lows
    MacroAction("block_short",           _seq(("LEFT",), ("LEFT",), ("LEFT",))),                                 # quick block

    # ===================================================================
    # 89-102: SAMPLE COMBOS (from in-game command list)
    # ===================================================================

    # --- Counter Hit df+2 starter ---
    MacroAction("sample_combo_1",        _seq(                                                                   # 54 dmg
        ("DOWN+RIGHT", "Y"),                                           # df+2 (counter hit)
        ("DOWN+RIGHT", "A"), ("Y",),                                   # df+3,2
        ("DOWN+RIGHT", "A"), ("B",), ("X",),                           # df+1,4,1
        ("RIGHT", "Y"),                                                # f+2
    )),
    MacroAction("sample_combo_2",        _seq(                                                                   # 61 dmg
        ("DOWN+RIGHT", "Y"),                                           # df+2 (counter hit)
        ("DOWN+RIGHT", "A"), ("Y",), ("X",),                           # df+3,2,1
        ("LEFT", "X"), ("Y",),                                         # b+1,2
        ("DOWN+RIGHT", "A"), ("B",), ("X",),                           # df+1,4,1
    )),
    MacroAction("sample_combo_3",        _seq(                                                                   # 67 dmg
        ("DOWN+RIGHT", "Y"),                                           # df+2 (counter hit)
        ("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "A"),     # f,n,d,df+3 (hell lancer)
        ("LEFT", "X"), ("Y",),                                         # b+1,2
        ("LEFT", "X"), ("Y",), ("X",),                                 # b+1,2,1
        ("DOWN+RIGHT", "X"), ("Y",), ("X",),                           # df+1,2,1
    )),

    # --- f,f+2 starter ---
    MacroAction("sample_combo_4",        _seq(                                                                   # 51 dmg
        ("RIGHT",), ("RIGHT", "Y"),                                    # f,f+2
        ("LEFT", "X"), ("Y",), ("X",),                                 # b+1,2,1
        ("RIGHT", "Y"),                                                # f+2
    )),
    MacroAction("sample_combo_5",        _seq(                                                                   # 56 dmg
        ("RIGHT",), ("RIGHT", "Y"),                                    # f,f+2
        ("LEFT", "X"), ("Y",), ("X",),                                 # b+1,2,1
        ("LEFT", "X"), ("B",), ("X",),                                 # b+1,4,1
    )),
    MacroAction("sample_combo_6",        _seq(                                                                   # 60 dmg
        ("RIGHT",), ("RIGHT", "Y"),                                    # f,f+2
        ("DOWN+RIGHT", "A"), ("Y",),                                   # df+3,2
        ("DOWN+RIGHT", "A"), ("B",), ("X",),                           # df+1,4,1
        ("DOWN+RIGHT", "X"), ("Y",), ("X",),                           # df+1,2,1
    )),

    # --- EWGF starter (f,n,d,df+2) ---
    MacroAction("sample_combo_7",        _seq(                                                                   # 50 dmg
        ("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "Y"),     # EWGF
        ("DOWN+RIGHT", "X"), ("Y",), ("X",),                           # df+1,2,1
        ("LEFT", "X"), ("Y",), ("X",), ("B",),                         # b+1,2,1,4
    )),
    MacroAction("sample_combo_8",        _seq(                                                                   # 54 dmg
        ("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "Y"),     # EWGF
        ("DOWN+RIGHT", "A"), ("Y",),                                   # df+3,2
        ("DOWN+RIGHT", "X"), ("Y",), ("X",),                           # df+1,2,1
        ("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "B"),     # f,n,d,df+4
    )),
    MacroAction("sample_combo_9",        _seq(                                                                   # 64 dmg
        ("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "Y"),     # EWGF
        ("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "Y"),     # EWGF follow-up
        ("LEFT", "X"), ("Y",),                                         # b+1,2
        ("X",), ("Y",), ("B",), ("X",),                                # 1,2,4,1
        ("RIGHT", "Y"),                                                # f+2
    )),

    # --- While rising ws+1,2 starter ---
    MacroAction("sample_combo_10",       _seq(                                                                   # 50 dmg
        ("NEUTRAL", "X"), ("Y",),                                      # ws+1,2
        ("X",), ("Y",), ("X",),                                        # 1,2,1
        ("RIGHT", "Y"),                                                # f+2
    )),
    MacroAction("sample_combo_11",       _seq(                                                                   # 54 dmg
        ("NEUTRAL", "X"), ("Y",),                                      # ws+1,2
        ("DOWN+RIGHT", "A"), ("B",),                                   # df+3,4
        ("DOWN+RIGHT", "X"), ("Y",), ("X",),                           # df+1,2,1
    )),
    MacroAction("sample_combo_12",       _seq(                                                                   # 58 dmg
        ("NEUTRAL", "X"), ("Y",),                                      # ws+1,2
        ("LEFT", "X"), ("B",), ("X",),                                 # b+1,4,1
        ("LEFT", "X"), ("B",), ("X",),                                 # b+1,4,1
        ("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "B"),     # f,n,d,df+4
    )),

    # --- While rising ws+2 starter ---
    MacroAction("sample_combo_13",       _seq(                                                                   # 57 dmg
        ("NEUTRAL", "Y"),                                              # ws+2
        ("X",), ("Y",), ("A",), ("B",),                                # 1,2,3,4
        ("LEFT", "A"), ("B",),                                         # b+3,4
        ("RIGHT", "Y"),                                                # f+2
    )),
    MacroAction("sample_combo_14",       _seq(                                                                   # 62 dmg
        ("NEUTRAL", "Y"),                                              # ws+2
        ("RIGHT",), ("NEUTRAL",), ("DOWN",), ("DOWN+RIGHT", "A"),     # f,n,d,df+3
        ("LEFT", "X"), ("Y",),                                         # b+1,2
        ("DOWN+RIGHT", "X"), ("Y",), ("X",),                           # df+1,2,1
    )),
]
# fmt: on

NUM_ACTIONS = len(ACTIONS)
ACTION_NAMES = [a.name for a in ACTIONS]


def get_action_seq(action_idx: int) -> tuple[tuple[str, ...], ...]:
    """Get the input sequence for an action index."""
    if not 0 <= action_idx < NUM_ACTIONS:
        return ACTIONS[0].seq
    return ACTIONS[action_idx].seq


def get_action_name(action_idx: int) -> str:
    if not 0 <= action_idx < NUM_ACTIONS:
        return "nothing"
    return ACTIONS[action_idx].name
