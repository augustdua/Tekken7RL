"""
Semi-automated tool to find updated memory addresses after a Tekken 7 patch.

Strategy:
1. Scan for known signature patterns in the game's memory.
2. Health offset is the easiest to find: start a match, take damage, scan for known value.
3. Player data pointer: scan for pointer that leads to the health offset region.

For full reliability, use Cheat Engine manually — this script provides a starting point.
"""

from __future__ import annotations

import argparse
import ctypes as ct
from ctypes import wintypes as wt
import configparser
import struct
import sys
from pathlib import Path

import psutil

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
MAX_HEALTH = 170


def find_pid() -> int | None:
    for proc in psutil.process_iter(["pid", "name"]):
        if proc.info["name"] == PROCESS_NAME:
            return proc.info["pid"]
    return None


def read_memory_block(handle: int, address: int, size: int) -> bytes | None:
    buf = ct.create_string_buffer(size)
    n = ct.c_size_t()
    ok = k32.ReadProcessMemory(handle, ct.c_void_p(address), buf, size, ct.byref(n))
    if ok and n.value == size:
        return buf.raw
    return None


def verify_current_addresses() -> None:
    """Check if current addresses.ini still works by reading P1 health."""
    from .game_reader import TekkenGameReader

    reader = TekkenGameReader()
    if not reader.attach():
        print("[FAIL] Cannot attach to Tekken 7. Is the game running?")
        return

    state = reader.read_state()
    if not state.is_valid:
        print("[FAIL] Could not read game state. Addresses may be outdated.")
        print("       Make sure you are in a match (Practice Mode).")
        return

    print(f"[OK] Game state read successfully!")
    print(f"     P1 health: {state.p1.health} / {MAX_HEALTH}")
    print(f"     P2 health: {state.p2.health} / {MAX_HEALTH}")
    print(f"     Frame count: {state.frame_count}")
    print(f"     P1 move_id: {state.p1.move_id}")
    print(f"     P2 move_id: {state.p2.move_id}")
    print(f"     Distance: {state.distance:.1f}")

    reader.detach()


def main() -> None:
    parser = argparse.ArgumentParser(description="Tekken 7 memory address verifier/updater")
    parser.add_argument("--verify", action="store_true", help="Verify current addresses work")
    args = parser.parse_args()

    if args.verify:
        verify_current_addresses()
    else:
        print("Usage:")
        print("  python -m src.memory.address_updater --verify")
        print()
        print("For finding new addresses after a patch, use Cheat Engine:")
        print("  1. Start Tekken 7, enter Practice Mode")
        print("  2. In CE, attach to TekkenGame-Win64-Shipping.exe")
        print("  3. Search for P1 health: start full health (170), take damage, search changed value")
        print("  4. The health address minus 0x360 (damage_taken offset) = player data base")
        print("  5. Find what accesses that address → pointer chain to module base")
        print("  6. Update addresses.ini with new offsets")


if __name__ == "__main__":
    main()
