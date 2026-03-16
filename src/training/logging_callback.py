"""
Comprehensive training logger for studying RL behavior.

Produces three CSV files:
  steps.csv    — every env step: action, reward breakdown, obs, game state
  rounds.csv   — per-round summary: outcome, health, reward, action histogram
  ppo.csv      — per PPO update: losses, entropy, KL, clip fraction, etc.

Also prints a human-readable summary to console after each round and PPO update.
"""

from __future__ import annotations

import csv
import logging
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from src.input.action_map import ACTIONS

logger = logging.getLogger(__name__)

OBS_LABELS = [
    "me_hp", "opp_hp", "distance",
    "me_x", "me_y", "opp_x", "opp_y",
    "me_attacking", "me_blocking", "me_getting_hit", "me_airborne",
    "opp_attacking", "opp_blocking", "opp_getting_hit", "opp_airborne",
    "me_move_id", "me_move_timer", "opp_move_id", "opp_move_timer",
    "me_recovery", "opp_recovery",
    "me_atk_startup", "opp_atk_startup", "me_atk_damage", "opp_atk_damage",
    "me_rage", "opp_rage", "me_side",
    "me_hit_dmg", "opp_hit_dmg",
    "me_atk_type", "opp_atk_type",
    "me_is_hittable", "opp_is_hittable",
    "me_is_actionable", "opp_is_actionable",
    "me_frame_adv", "opp_frame_adv",
    "me_stun_frames", "opp_stun_frames",
]

ACTION_NAMES = [a.name for a in ACTIONS]

# ── Step-level CSV ────────────────────────────────────────────────

STEP_HEADER = (
    ["timestep", "round", "step_in_round", "action_id", "action_name",
     "reward", "r_health_delta", "r_hit_damage",
     "r_combo_scale", "r_combo_finish", "combo_hits", "combo_damage",
     "r_ko", "r_round_result", "r_simulated_ko",
     "r_block", "r_proximity", "r_time", "r_diversity", "dmg_dealt", "dmg_taken",
     "me_hp_pct", "opp_hp_pct", "frame_count"]
    + OBS_LABELS
)

# ── Round-level CSV ───────────────────────────────────────────────

ROUND_HEADER = [
    "round", "timestep_start", "timestep_end", "steps", "duration_sec",
    "result", "me_final_hp", "opp_final_hp",
    "total_reward", "total_dmg_dealt", "total_dmg_taken",
    "unique_actions",
] + [f"act_{name}" for name in ACTION_NAMES]

# ── PPO update CSV ────────────────────────────────────────────────

PPO_HEADER = [
    "update", "timestep", "wall_time",
    "policy_loss", "value_loss", "entropy_loss",
    "approx_kl", "clip_fraction", "explained_variance",
    "learning_rate", "fps",
    "mean_reward", "mean_ep_len",
]


class DetailedLoggingCallback(BaseCallback):
    """Logs every step, every round summary, and every PPO update to CSV + console."""

    def __init__(self, log_dir: str | Path = "results/logs", verbose: int = 1,
                 append: bool = False):
        super().__init__(verbose)
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._append = append

        self._step_file = None
        self._step_writer = None
        self._round_file = None
        self._round_writer = None
        self._ppo_file = None
        self._ppo_writer = None

        self._round_actions: list[int] = []
        self._round_rewards: list[float] = []
        self._round_dmg_dealt: int = 0
        self._round_dmg_taken: int = 0
        self._round_combos: int = 0
        self._round_max_combo: int = 0
        self._round_start_ts: int = 0
        self._round_start_wall: float = 0.0
        self._current_round: int = 0
        self._ppo_update_count: int = 0
        self._train_start: float = 0.0

    def _on_training_start(self) -> None:
        self._train_start = time.time()
        mode = "a" if self._append else "w"

        sf = open(self._log_dir / "steps.csv", mode, newline="", buffering=1)
        self._step_file = sf
        self._step_writer = csv.writer(sf)
        if not self._append:
            self._step_writer.writerow(STEP_HEADER)

        rf = open(self._log_dir / "rounds.csv", mode, newline="", buffering=1)
        self._round_file = rf
        self._round_writer = csv.writer(rf)
        if not self._append:
            self._round_writer.writerow(ROUND_HEADER)

        pf = open(self._log_dir / "ppo.csv", mode, newline="", buffering=1)
        self._ppo_file = pf
        self._ppo_writer = csv.writer(pf)
        if not self._append:
            self._ppo_writer.writerow(PPO_HEADER)

        logger.info("Logging to %s  (steps.csv, rounds.csv, ppo.csv) [%s]",
                     self._log_dir, "append" if self._append else "new")

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        actions = self.locals.get("actions", [])
        new_obs = self.locals.get("new_obs", self.locals.get("obs_tensor", None))
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])

        for i in range(len(infos)):
            info = infos[i]
            action = int(actions[i]) if i < len(actions) else -1
            reward = float(rewards[i]) if i < len(rewards) else 0.0
            done = bool(dones[i]) if i < len(dones) else False

            env = self._get_env(i)
            bd = None
            if env is not None and hasattr(env, "_reward_calc"):
                bd = env._reward_calc.last_breakdown

            rnd = info.get("round", self._current_round)
            step_in_round = info.get("step_count", 0)
            me_hp_pct = info.get("p1_health", 0)
            opp_hp_pct = info.get("p2_health", 0)
            fc = info.get("frame_count", 0)

            # Track round-level accumulators
            if rnd != self._current_round:
                self._current_round = rnd
                self._round_actions = []
                self._round_rewards = []
                self._round_dmg_dealt = 0
                self._round_dmg_taken = 0
                self._round_combos = 0
                self._round_max_combo = 0
                self._round_start_ts = self.num_timesteps
                self._round_start_wall = time.time()

            self._round_actions.append(action)
            self._round_rewards.append(reward)
            if bd:
                self._round_dmg_dealt += bd.damage_dealt
                self._round_dmg_taken += bd.damage_taken
                if bd.combo_hits >= 2:
                    self._round_combos += 1
                    self._round_max_combo = max(self._round_max_combo, bd.combo_hits)

            obs_vals = []
            if new_obs is not None:
                try:
                    obs_arr = np.array(new_obs[i]).flatten()
                    obs_vals = [f"{v:.4f}" for v in obs_arr[:len(OBS_LABELS)]]
                except Exception:
                    obs_vals = []
            while len(obs_vals) < len(OBS_LABELS):
                obs_vals.append("")

            row = [
                self.num_timesteps, rnd, step_in_round,
                action, ACTION_NAMES[action] if 0 <= action < len(ACTION_NAMES) else "?",
                f"{reward:.5f}",
                f"{bd.health_delta:.5f}" if bd else "",
                f"{bd.hit_damage:.5f}" if bd else "",
                f"{bd.combo_scale:.5f}" if bd else "",
                f"{bd.combo_finish:.5f}" if bd else "",
                bd.combo_hits if bd else "",
                bd.combo_damage if bd else "",
                f"{bd.ko_bonus:.5f}" if bd else "",
                f"{bd.round_result:.5f}" if bd else "",
                f"{bd.simulated_ko:.5f}" if bd else "",
                f"{bd.block_bonus:.5f}" if bd else "",
                f"{bd.proximity:.5f}" if bd else "",
                f"{bd.time_penalty:.5f}" if bd else "",
                f"{bd.diversity:.5f}" if bd else "",
                bd.damage_dealt if bd else "",
                bd.damage_taken if bd else "",
                me_hp_pct, opp_hp_pct, fc,
            ] + obs_vals

            self._step_writer.writerow(row)

            if done:
                self._write_round_summary(info)

        return True

    def _write_round_summary(self, info: dict) -> None:
        won = info.get("round_won", None)
        result = "WIN" if won else ("LOSS" if won is False else "UNKNOWN")
        me_hp = info.get("p1_health", 0)
        opp_hp = info.get("p2_health", 0)

        counts = Counter(self._round_actions)
        action_hist = [counts.get(i, 0) for i in range(len(ACTION_NAMES))]
        unique = len(counts)
        duration = time.time() - self._round_start_wall if self._round_start_wall else 0

        row = [
            self._current_round,
            self._round_start_ts,
            self.num_timesteps,
            len(self._round_actions),
            f"{duration:.1f}",
            result,
            me_hp,
            opp_hp,
            f"{sum(self._round_rewards):.4f}",
            self._round_dmg_dealt,
            self._round_dmg_taken,
            unique,
        ] + action_hist

        self._round_writer.writerow(row)

        if self.verbose:
            top3 = counts.most_common(3)
            top3_str = ", ".join(f"{ACTION_NAMES[a]}({c})" for a, c in top3)
            logger.info(
                "Round %d %s | steps=%d  me_hp=%d  opp_hp=%d  "
                "reward=%.3f  dmg_dealt=%d  dmg_taken=%d  "
                "combos=%d  max_combo=%d-hit  "
                "unique_acts=%d  top3=[%s]",
                self._current_round, result,
                len(self._round_actions), me_hp, opp_hp,
                sum(self._round_rewards),
                self._round_dmg_dealt, self._round_dmg_taken,
                self._round_combos, self._round_max_combo,
                unique, top3_str,
            )

    def _on_rollout_end(self) -> None:
        """Called after PPO collects a full rollout and before the update."""
        pass

    def _on_training_end(self) -> None:
        for f in (self._step_file, self._round_file, self._ppo_file):
            if f:
                f.close()
        elapsed = time.time() - self._train_start
        logger.info("Training finished. Total wall time: %.1fs", elapsed)
        logger.info("Logs saved to %s", self._log_dir)

    def _get_env(self, idx: int = 0):
        """Unwrap through VecFrameStack/DummyVecEnv to access TekkenEnv."""
        try:
            env = self.training_env
            while hasattr(env, "venv"):
                env = env.venv
            if hasattr(env, "envs"):
                raw = env.envs[idx]
                return raw.unwrapped if hasattr(raw, "unwrapped") else raw
            return None
        except Exception:
            return None


class PPOMetricsCallback(BaseCallback):
    """
    Captures PPO update metrics after each training iteration.

    SB3 logs these internally; this callback reads them and writes to ppo.csv
    so you don't need TensorBoard to study the math.
    """

    def __init__(self, log_dir: str | Path = "results/logs", verbose: int = 1,
                 append: bool = False):
        super().__init__(verbose)
        self._log_dir = Path(log_dir)
        self._append = append
        self._ppo_file = None
        self._ppo_writer = None
        self._update_count = 0
        self._last_n_updates = 0

    def _on_training_start(self) -> None:
        self._log_dir.mkdir(parents=True, exist_ok=True)
        mode = "a" if self._append else "w"
        pf = open(self._log_dir / "ppo.csv", mode, newline="", buffering=1)
        self._ppo_file = pf
        self._ppo_writer = csv.writer(pf)
        if not self._append:
            self._ppo_writer.writerow(PPO_HEADER)

    def _on_step(self) -> bool:
        n_updates = getattr(self.model, "_n_updates", 0)
        if n_updates <= self._last_n_updates:
            return True
        self._last_n_updates = n_updates

        log = self.model.logger.name_to_value
        if not log:
            return True

        self._update_count += 1

        row = [
            self._update_count,
            self.num_timesteps,
            f"{time.time():.1f}",
            f"{log.get('train/policy_gradient_loss', 0):.6f}",
            f"{log.get('train/value_loss', 0):.6f}",
            f"{log.get('train/entropy_loss', 0):.6f}",
            f"{log.get('train/approx_kl', 0):.6f}",
            f"{log.get('train/clip_fraction', 0):.4f}",
            f"{log.get('train/explained_variance', 0):.4f}",
            f"{log.get('train/learning_rate', 0):.6f}",
            f"{log.get('time/fps', 0):.0f}",
            f"{log.get('rollout/ep_rew_mean', 0):.4f}",
            f"{log.get('rollout/ep_len_mean', 0):.1f}",
        ]
        self._ppo_writer.writerow(row)

        if self.verbose:
            logger.info(
                "PPO #%d | ts=%d  pi_loss=%.4f  v_loss=%.4f  "
                "entropy=%.4f  kl=%.5f  clip=%.3f  "
                "exp_var=%.3f  lr=%.2e  fps=%.0f  "
                "ep_rew=%.3f  ep_len=%.0f",
                self._update_count, self.num_timesteps,
                log.get("train/policy_gradient_loss", 0),
                log.get("train/value_loss", 0),
                log.get("train/entropy_loss", 0),
                log.get("train/approx_kl", 0),
                log.get("train/clip_fraction", 0),
                log.get("train/explained_variance", 0),
                log.get("train/learning_rate", 0),
                log.get("time/fps", 0),
                log.get("rollout/ep_rew_mean", 0),
                log.get("rollout/ep_len_mean", 0),
            )

        return True

    def _on_training_end(self) -> None:
        if self._ppo_file:
            self._ppo_file.close()
