"""
Reads Tekken 7 process memory via Windows ReadProcessMemory API.

Uses a static pointer chain (module_base + 0x035035B8 -> dereference -> player data)
which works in both Practice and Arcade modes.
"""

from __future__ import annotations

import configparser
import ctypes as ct
from ctypes import wintypes as wt
import logging
import struct
from pathlib import Path

import psutil

from .player_state import PlayerState, GameState

logger = logging.getLogger(__name__)

PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400

k32 = ct.WinDLL("kernel32", use_last_error=True)

k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
k32.OpenProcess.restype = wt.HANDLE

k32.ReadProcessMemory.argtypes = [
    wt.HANDLE, wt.LPCVOID, wt.LPVOID, ct.c_size_t, ct.POINTER(ct.c_size_t),
]
k32.ReadProcessMemory.restype = wt.BOOL

k32.CloseHandle.argtypes = [wt.HANDLE]
k32.CloseHandle.restype = wt.BOOL


PROCESS_NAME = "TekkenGame-Win64-Shipping.exe"


class TekkenGameReader:
    """Reads game state from Tekken 7 process memory."""

    def __init__(
        self,
        address_path: str | Path | None = None,
        swap_players: bool = True,
    ):
        """
        Args:
            address_path: Path to addresses.ini.
            swap_players: If True, swap P1/P2 in the returned GameState.
                In the current game version, the first memory pointer is
                the opponent and the second is the player. swap_players=True
                corrects this so GameState.p1 = the keyboard-controlled player.
        """
        if address_path is None:
            address_path = Path(__file__).parent / "addresses.ini"
        self._load_addresses(Path(address_path))
        self._swap_players = swap_players

        self._pid: int | None = None
        self._handle: int | None = None
        self._module_base: int | None = None
        self._player_data_base: int | None = None

    # ── Address loading ──────────────────────────────────────────────

    def _load_addresses(self, path: Path) -> None:
        cfg = configparser.ConfigParser()
        cfg.read(str(path))

        raw = cfg["MemoryAddressOffsets"]["player_data_pointer_offset"]
        self._pointer_chain = [int(x, 16) for x in raw.split()]

        self._p2_offset = int(cfg["MemoryAddressOffsets"]["p2_data_offset"], 16)

        game = cfg["GameDataAddress"]
        self._game_offsets = {k: int(v, 16) for k, v in game.items()}

        player = cfg["PlayerDataAddress"]
        self._player_offsets = {k: int(v, 16) for k, v in player.items()}

        end = cfg["EndBlockPlayerDataAddress"]
        self._end_block_offsets = {k: int(v, 16) for k, v in end.items()}

    # ── Process attachment ───────────────────────────────────────────

    def attach(self) -> bool:
        """Find and attach to the Tekken 7 process. Returns True on success."""
        pid = self._find_pid()
        if pid is None:
            logger.warning("Tekken 7 process not found")
            return False

        if pid == self._pid and self._handle is not None:
            return True

        self._close_handle()
        handle = k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, pid)
        if not handle:
            logger.error("OpenProcess failed for PID %d (error %d)", pid, ct.get_last_error())
            return False

        self._pid = pid
        self._handle = handle
        self._module_base = self._find_module_base(pid)

        if self._module_base is None:
            logger.error("Could not find module base for %s", PROCESS_NAME)
            self._close_handle()
            return False

        logger.info("Attached to Tekken 7 (PID=%d, base=0x%X)", pid, self._module_base)
        return True

    def detach(self) -> None:
        self._close_handle()
        self._pid = None
        self._module_base = None
        self._player_data_base = None

    def invalidate_cache(self) -> None:
        """Force re-resolution of the pointer chain on next read_state()."""
        self._player_data_base = None
        logger.info("Pointer cache invalidated — will re-resolve on next read")

    def reset_damage_baselines(self) -> None:
        """No-op. Kept for API compat; 0x1508 health_percent resets automatically each round."""
        pass

    @property
    def is_attached(self) -> bool:
        return self._handle is not None and self._pid is not None

    # ── State reading ────────────────────────────────────────────────

    def read_state(self) -> GameState:
        """Read a full game state snapshot. Returns GameState with is_valid=False on failure."""
        if not self.is_attached:
            if not self.attach():
                return GameState(is_valid=False)

        player_data_base = self._resolve_player_base()
        if player_data_base is None or player_data_base == 0:
            return GameState(is_valid=False)

        self._player_data_base = player_data_base
        p2_base = player_data_base + self._p2_offset

        mem_p1 = self._read_player(player_data_base)
        mem_p2 = self._read_player(p2_base)

        if not (1 <= mem_p1.char_id <= 60) or not (1 <= mem_p2.char_id <= 60):
            return GameState(is_valid=False)

        end_p1 = self._read_end_block(player_data_base)
        end_p2 = self._read_end_block(p2_base)

        frame_count = self._read_int(player_data_base + self._game_offsets.get("frame_count", 0))
        facing = self._read_int(player_data_base + self._game_offsets.get("facing", 0))
        timer = self._read_int(player_data_base + self._game_offsets.get("timer_in_frames", 0))

        if self._swap_players:
            p1, p2 = mem_p2, mem_p1
            end_p1, end_p2 = end_p2, end_p1
        else:
            p1, p2 = mem_p1, mem_p2

        return GameState(
            p1=p1,
            p2=p2,
            frame_count=frame_count,
            facing=facing,
            timer=timer,
            p1_round_wins=end_p1.get("round_wins", 0),
            p2_round_wins=end_p2.get("round_wins", 0),
            p1_combo_counter=end_p1.get("display_combo_counter", 0),
            p1_combo_damage=end_p1.get("display_combo_damage", 0),
            p2_combo_counter=end_p2.get("display_combo_counter", 0),
            p2_combo_damage=end_p2.get("display_combo_damage", 0),
            is_valid=True,
        )

    def _read_end_block(self, base: int) -> dict[str, int]:
        """Read end-block fields (round wins, combo display) for a player."""
        result = {}
        for name, offset in self._end_block_offsets.items():
            result[name] = self._read_int(base + offset)
        return result

    def _read_player(self, base: int) -> PlayerState:
        off = self._player_offsets
        valid_fields = {f.name for f in PlayerState.__dataclass_fields__.values()}

        float_fields = {"x", "y", "z"}
        values = {}
        for name, offset in off.items():
            if name not in valid_fields:
                continue
            addr = base + offset
            if name in float_fields:
                values[name] = self._read_float(addr)
            else:
                values[name] = self._read_int(addr)

        return PlayerState(**values)

    # ── Player base resolution ────────────────────────────────────────

    def _resolve_player_base(self) -> int | None:
        """
        Find the player data base address via the static pointer chain.

        The pointer at module_base + 0x035035B8 is valid for both Practice
        and Arcade modes (verified via correlate_360.py and dump_struct_v2.py).
        Between rounds frame_count freezes — that's normal, not stale.
        We only return None if the pointer chain itself gives 0/None.
        """
        if self._player_data_base is not None:
            return self._player_data_base

        base = self._resolve_pointer_chain()
        if base is not None and base != 0:
            self._player_data_base = base
            return base

        return None

    def _resolve_pointer_chain(self) -> int | None:
        """Follow the static pointer chain to find the player data base address."""
        if self._module_base is None:
            return None

        address = self._module_base + self._pointer_chain[0]

        for next_offset in self._pointer_chain[1:]:
            ptr = self._read_int64(address)
            if ptr == 0 or ptr is None:
                return None
            address = ptr + next_offset

        final = self._read_int64(address)
        return final if final and final != 0 else None

    # ── Low-level memory reads ───────────────────────────────────────

    def _read_int(self, address: int) -> int:
        buf = ct.c_int32()
        n = ct.c_size_t()
        ok = k32.ReadProcessMemory(self._handle, ct.c_void_p(address), ct.byref(buf), 4, ct.byref(n))
        if not ok:
            return 0
        return buf.value

    def _read_int64(self, address: int) -> int | None:
        buf = ct.c_uint64()
        n = ct.c_size_t()
        ok = k32.ReadProcessMemory(self._handle, ct.c_void_p(address), ct.byref(buf), 8, ct.byref(n))
        if not ok:
            return None
        return buf.value

    def _read_float(self, address: int) -> float:
        buf = ct.c_int32()
        n = ct.c_size_t()
        ok = k32.ReadProcessMemory(self._handle, ct.c_void_p(address), ct.byref(buf), 4, ct.byref(n))
        if not ok:
            return 0.0
        return struct.unpack("<f", struct.pack("<I", buf.value & 0xFFFFFFFF))[0]

    # ── Process discovery ────────────────────────────────────────────

    @staticmethod
    def _find_pid() -> int | None:
        for proc in psutil.process_iter(["pid", "name"]):
            if proc.info["name"] == PROCESS_NAME:
                return proc.info["pid"]
        return None

    @staticmethod
    def _find_module_base(pid: int) -> int | None:
        """Find the base address of the main executable module."""
        PROCESS_QUERY_INFO = 0x0400
        PROCESS_VM_READ_FLAG = 0x0010
        h_process = k32.OpenProcess(PROCESS_QUERY_INFO | PROCESS_VM_READ_FLAG, False, pid)
        if not h_process:
            return None

        try:
            HMODULE = ct.c_uint64
            MAX_MODULES = 1024
            psapi = ct.WinDLL("psapi", use_last_error=True)

            psapi.EnumProcessModulesEx.argtypes = [
                wt.HANDLE, ct.POINTER(HMODULE * MAX_MODULES),
                wt.DWORD, ct.POINTER(wt.DWORD), wt.DWORD,
            ]
            psapi.EnumProcessModulesEx.restype = wt.BOOL

            psapi.GetModuleBaseNameW.argtypes = [
                wt.HANDLE, HMODULE, ct.c_wchar_p, wt.DWORD,
            ]
            psapi.GetModuleBaseNameW.restype = wt.DWORD

            h_modules = (HMODULE * MAX_MODULES)()
            cb_needed = wt.DWORD()
            ok = psapi.EnumProcessModulesEx(
                h_process, ct.byref(h_modules), ct.sizeof(h_modules),
                ct.byref(cb_needed), 0x03,  # LIST_MODULES_ALL
            )
            if not ok:
                return None

            n_modules = cb_needed.value // ct.sizeof(HMODULE)
            for i in range(n_modules):
                mod_name = ct.create_unicode_buffer(260)
                psapi.GetModuleBaseNameW(h_process, h_modules[i], mod_name, 260)
                if mod_name.value == PROCESS_NAME:
                    return h_modules[i]
            return None
        finally:
            k32.CloseHandle(h_process)

    def _close_handle(self) -> None:
        if self._handle:
            k32.CloseHandle(self._handle)
            self._handle = None
