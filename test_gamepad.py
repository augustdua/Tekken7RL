"""
Simple gamepad test — sends attacks and prints what happens.
Run as Admin. Watch the game screen — your character should punch/kick.
"""
import sys
import time
import ctypes

sys.stdout.reconfigure(line_buffering=True)

is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
print(f"Running as Admin: {is_admin}")
if not is_admin:
    print("*** Must run as Admin for gamepad to work! ***")
    sys.exit(1)

from src.input.gamepad import VirtualGamepad
from src.input.action_map import ACTIONS

pad = VirtualGamepad()
print("Virtual gamepad created.")
print()
print("Sending inputs in 3 seconds — watch Tekken!")
print("Your character should throw punches and kicks.")
time.sleep(3)

actions_to_test = [
    (1, "Left Punch (X)"),
    (1, "Left Punch (X)"),
    (2, "Right Punch (Y)"),
    (3, "Left Kick (A)"),
    (4, "Right Kick (B)"),
    (7, "Walk Forward"),
    (7, "Walk Forward"),
    (1, "Left Punch (X)"),
    (8, "Walk Back"),
    (8, "Walk Back"),
    (3, "Left Kick (A)"),
    (5, "LP+RP (X+Y)"),
    (10, "Down"),
    (15, "Down+LP (crouch punch)"),
    (15, "Down+LP (crouch punch)"),
    (0, "Nothing (neutral)"),
]

for action_idx, desc in actions_to_test:
    print(f"  Sending: {desc} (action={action_idx})...", end="", flush=True)
    pad.execute_action(action_idx)
    time.sleep(0.3)
    print(" done", flush=True)

print()
print("Test complete. Did your character move/attack?")
print("If nothing happened:")
print("  1. Make sure Tekken recognizes the virtual Xbox controller")
print("  2. Go to Tekken Options > Controller Settings")
print("  3. The virtual pad should show as 'Controller (XBOX 360 For Windows)'")
print("  4. Make sure it's assigned to the player slot you're controlling")

pad.close()
