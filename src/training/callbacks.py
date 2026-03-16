"""
Custom Stable Baselines 3 callbacks for Tekken RL training.

Tracks win rate, handles curriculum difficulty scaling, and manages checkpoints.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

logger = logging.getLogger(__name__)


def _unwrap_tekken_env(vec_env, idx: int = 0):
    """Dig through VecFrameStack / DummyVecEnv wrappers to find the TekkenEnv."""
    env = vec_env
    while hasattr(env, "venv"):
        env = env.venv
    if hasattr(env, "envs"):
        raw = env.envs[idx]
        return raw.unwrapped if hasattr(raw, "unwrapped") else raw
    return None


class WinRateCallback(BaseCallback):
    """
    Tracks round win/loss rate and logs to TensorBoard.
    Uses the actual round_won flag from the environment info dict.
    """

    def __init__(self, window_size: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self._outcomes: list[bool] = []
        self._window = window_size

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for info, done in zip(infos, dones):
            if done and "round_won" in info:
                self._outcomes.append(info["round_won"])

        if len(self._outcomes) >= self._window and self.n_calls % 2048 == 0:
            recent = self._outcomes[-self._window:]
            winrate = sum(recent) / len(recent)
            self.logger.record("tekken/win_rate", winrate)
            self.logger.record("tekken/total_rounds", len(self._outcomes))
            if self.verbose:
                logger.info(
                    "Win rate: %.1f%%  (%d/%d recent, %d total rounds)",
                    winrate * 100, sum(recent), len(recent), len(self._outcomes),
                )

        return True


class CheckpointCallback(BaseCallback):
    """Saves model checkpoints at regular intervals."""

    def __init__(
        self,
        save_dir: str | Path = "results/models",
        save_freq: int = 50_000,
        name_prefix: str = "tekken_ppo",
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self._save_dir = Path(save_dir)
        self._save_freq = save_freq
        self._name_prefix = name_prefix
        self._save_dir.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self._save_freq == 0:
            path = self._save_dir / f"{self._name_prefix}_{self.num_timesteps}"
            self.model.save(str(path))
            if self.verbose > 0:
                logger.info("Saved checkpoint: %s", path)
        return True


class RewardShapingAnnealCallback(BaseCallback):
    """
    Linearly anneals the reward shaping weight from 1.0 to 0.0 over training.
    This lets the agent discover behaviors via shaping early, then refine
    with the pure health-delta signal later.
    """

    def __init__(self, total_timesteps: int, verbose: int = 0):
        super().__init__(verbose)
        self._total = total_timesteps

    def _on_step(self) -> bool:
        progress = min(1.0, self.num_timesteps / self._total)
        new_weight = max(0.0, 1.0 - progress)

        env = _unwrap_tekken_env(self.training_env)
        if env is not None:
            if hasattr(env, "_reward_calc"):
                env._reward_calc.config.shaping_weight = new_weight

        self.logger.record("tekken/shaping_weight", new_weight)
        return True
