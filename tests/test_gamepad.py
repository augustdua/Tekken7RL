"""
Tests for the virtual gamepad and action map.

Run:
    pytest tests/test_gamepad.py -v
"""

import pytest

from src.input.action_map import (
    ActionMap, ACTIONS, NUM_ACTIONS, TekkenAction, Direction, TekkenButton,
)


def _vgamepad_available() -> bool:
    try:
        import vgamepad as vg
        pad = vg.VX360Gamepad()
        pad.reset()
        pad.update()
        return True
    except Exception:
        return False


class TestActionMap:
    def test_num_actions(self):
        am = ActionMap(player_on_left=True)
        assert am.num_actions == NUM_ACTIONS
        assert am.num_actions > 0

    def test_nothing_action(self):
        am = ActionMap(player_on_left=True)
        action = am.get_action(0)
        assert action.name == "nothing"
        assert action.direction == Direction.NEUTRAL
        assert action.buttons == ()

    def test_left_punch(self):
        am = ActionMap(player_on_left=True)
        action = am.get_action(1)
        assert action.name == "LP"
        assert TekkenButton.LP in action.buttons

    def test_side_flip(self):
        """When player is on right side, forward becomes back and vice versa."""
        am = ActionMap(player_on_left=False)
        # Action 7 = "forward" — should flip to BACK when on right
        action = am.get_action(7)
        assert action.direction == Direction.BACK

        # Action 8 = "back" — should flip to FORWARD when on right
        action = am.get_action(8)
        assert action.direction == Direction.FORWARD

    def test_no_flip_for_neutral(self):
        am = ActionMap(player_on_left=False)
        action = am.get_action(0)
        assert action.direction == Direction.NEUTRAL

    def test_invalid_action_returns_nothing(self):
        am = ActionMap(player_on_left=True)
        action = am.get_action(-1)
        assert action.name == "nothing"
        action = am.get_action(9999)
        assert action.name == "nothing"

    def test_all_actions_valid(self):
        am = ActionMap(player_on_left=True)
        for i in range(NUM_ACTIONS):
            action = am.get_action(i)
            assert isinstance(action, TekkenAction)
            assert isinstance(action.direction, Direction)


class TestGamepad:
    @pytest.mark.skipif(
        not _vgamepad_available(),
        reason="vgamepad not installed or ViGEm not available",
    )
    def test_create_gamepad(self):
        from src.input.gamepad import VirtualGamepad
        gp = VirtualGamepad()
        gp.execute_action(0)  # nothing
        gp.execute_action(1)  # LP
        gp.close()
