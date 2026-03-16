"""
Tests for the memory reader module.

Run with Tekken 7 open in Practice Mode:
    pytest tests/test_memory.py -v

Without the game running, only unit tests (no live reads) will pass.
"""

import pytest

from src.memory.player_state import PlayerState, GameState, MAX_HEALTH
from src.memory.game_reader import TekkenGameReader


def _game_is_running() -> bool:
    try:
        import psutil
        for p in psutil.process_iter(["name"]):
            if p.info["name"] == "TekkenGame-Win64-Shipping.exe":
                return True
    except Exception:
        pass
    return False


# ── Unit tests (no game required) ────────────────────────────────────

class TestPlayerState:
    def test_health_full(self):
        p = PlayerState(damage_taken=0)
        assert p.health == MAX_HEALTH
        assert p.health_ratio == 1.0

    def test_health_partial(self):
        p = PlayerState(damage_taken=50)
        assert p.health == 120
        assert abs(p.health_ratio - 120 / 170) < 1e-6

    def test_health_dead(self):
        p = PlayerState(damage_taken=200)
        assert p.health == 0
        assert p.health_ratio == 0.0

    def test_is_attacking(self):
        for state_val in (3, 4, 5):
            p = PlayerState(simple_move_state=state_val)
            assert p.is_attacking

    def test_not_attacking(self):
        p = PlayerState(simple_move_state=0)
        assert not p.is_attacking

    def test_has_rage(self):
        p = PlayerState(rage_flag=1)
        assert p.has_rage

    def test_no_rage(self):
        p = PlayerState(rage_flag=0)
        assert not p.has_rage


class TestGameState:
    def test_distance(self):
        p1 = PlayerState(x=100.0, y=0.0)
        p2 = PlayerState(x=400.0, y=0.0)
        gs = GameState(p1=p1, p2=p2)
        assert abs(gs.distance - 300.0) < 1e-3

    def test_round_over_p1_dead(self):
        p1 = PlayerState(damage_taken=200)
        p2 = PlayerState(damage_taken=0)
        gs = GameState(p1=p1, p2=p2)
        assert gs.round_over

    def test_round_not_over(self):
        p1 = PlayerState(damage_taken=50)
        p2 = PlayerState(damage_taken=80)
        gs = GameState(p1=p1, p2=p2)
        assert not gs.round_over


# ── Integration tests (require Tekken 7 running) ─────────────────────

class TestGameReaderLive:
    """These tests require Tekken 7 to be running in Practice Mode."""

    @pytest.fixture
    def reader(self):
        r = TekkenGameReader()
        yield r
        r.detach()

    @pytest.mark.skipif(
        not _game_is_running(),
        reason="Tekken 7 not running",
    )
    def test_attach(self, reader: TekkenGameReader):
        assert reader.attach()
        assert reader.is_attached

    @pytest.mark.skipif(
        not _game_is_running(),
        reason="Tekken 7 not running",
    )
    def test_read_state(self, reader: TekkenGameReader):
        assert reader.attach()
        state = reader.read_state()
        assert state.is_valid
        assert 0 <= state.p1.health <= MAX_HEALTH
        assert 0 <= state.p2.health <= MAX_HEALTH
        assert state.frame_count > 0
