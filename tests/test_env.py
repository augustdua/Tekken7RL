"""
Tests for the Gymnasium environment.

Run:
    pytest tests/test_env.py -v
"""

import numpy as np
import pytest

from src.env.observation import build_observation, OBS_DIM
from src.env.reward import RewardCalculator, RewardConfig
from src.memory.player_state import PlayerState, GameState, MAX_HEALTH


class TestObservation:
    def test_shape(self):
        state = GameState(
            p1=PlayerState(),
            p2=PlayerState(),
            is_valid=True,
        )
        obs = build_observation(state, player_idx=1)
        assert obs.shape == (OBS_DIM,)
        assert obs.dtype == np.float32

    def test_full_health_values(self):
        state = GameState(
            p1=PlayerState(damage_taken=0),
            p2=PlayerState(damage_taken=0),
            is_valid=True,
        )
        obs = build_observation(state, player_idx=1)
        assert abs(obs[0] - 1.0) < 1e-5  # my health = full
        assert abs(obs[1] - 1.0) < 1e-5  # opp health = full

    def test_half_health(self):
        state = GameState(
            p1=PlayerState(damage_taken=85),
            p2=PlayerState(damage_taken=0),
            is_valid=True,
        )
        obs = build_observation(state, player_idx=1)
        assert obs[0] == pytest.approx(85 / MAX_HEALTH, abs=0.01)


class TestReward:
    def test_no_damage_no_reward(self):
        calc = RewardCalculator(RewardConfig(time_penalty=0, shaping_weight=0))
        state = GameState(
            p1=PlayerState(damage_taken=0),
            p2=PlayerState(damage_taken=0),
            is_valid=True,
        )
        calc.reset(state)
        reward = calc.compute(state)
        assert reward == 0.0

    def test_dealing_damage_positive(self):
        calc = RewardCalculator(RewardConfig(time_penalty=0, shaping_weight=0))
        state0 = GameState(
            p1=PlayerState(damage_taken=0),
            p2=PlayerState(damage_taken=0),
            is_valid=True,
        )
        calc.reset(state0)

        state1 = GameState(
            p1=PlayerState(damage_taken=0),
            p2=PlayerState(damage_taken=30),
            is_valid=True,
        )
        reward = calc.compute(state1)
        assert reward > 0

    def test_taking_damage_negative(self):
        calc = RewardCalculator(RewardConfig(time_penalty=0, shaping_weight=0))
        state0 = GameState(
            p1=PlayerState(damage_taken=0),
            p2=PlayerState(damage_taken=0),
            is_valid=True,
        )
        calc.reset(state0)

        state1 = GameState(
            p1=PlayerState(damage_taken=30),
            p2=PlayerState(damage_taken=0),
            is_valid=True,
        )
        reward = calc.compute(state1)
        assert reward < 0

    def test_ko_bonus(self):
        calc = RewardCalculator(RewardConfig(
            ko_bonus=0.2,
            round_win_bonus=0.5,
            time_penalty=0,
            shaping_weight=1.0,
        ))
        state0 = GameState(
            p1=PlayerState(damage_taken=0),
            p2=PlayerState(damage_taken=160),
            is_valid=True,
        )
        calc.reset(state0)

        # Opponent dies
        state1 = GameState(
            p1=PlayerState(damage_taken=0),
            p2=PlayerState(damage_taken=180),
            is_valid=True,
        )
        reward = calc.compute(state1)
        # Should include health delta + KO bonus + round win bonus
        assert reward > 0.5
