"""
Main training entry point for the Tekken 7 RL agent.

Supports frame stacking (VecFrameStack) for temporal context without LSTM overhead.

Usage:
    python -m src.training.train --config configs/ppo12_framestack.yaml
    python -m src.training.train --config configs/phase2_macros.yaml
    python -m src.training.train  # Uses defaults
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import yaml
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from src.env.tekken_env import TekkenEnv
from src.env.reward import RewardConfig
from .callbacks import WinRateCallback, CheckpointCallback, RewardShapingAnnealCallback
from .logging_callback import DetailedLoggingCallback, PPOMetricsCallback

logger = logging.getLogger(__name__)


def _setup_logging(log_dir: str = "results/logs", append: bool = False) -> None:
    """Configure logging to both console and a persistent log file."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)

    file_mode = "a" if append else "w"
    fh = logging.FileHandler(Path(log_dir) / "training.log", mode=file_mode, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)

DEFAULT_CONFIG = {
    "training": {
        "total_timesteps": 300_000,
        "learning_rate": 2.5e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "policy": "MlpPolicy",
        "device": "auto",
        "frame_stack": 1,
    },
    "environment": {
        "player_idx": 1,
        "frame_skip": 6,
        "max_steps_per_round": 500,
        "mode": "practice",
    },
    "reward": {
        "health_delta_scale": 1.0,
        "hit_damage_bonus": 0.3,
        "ko_bonus": 0.2,
        "round_win_bonus": 0.5,
        "round_loss_penalty": -0.5,
        "combo_hit_bonus": 0.05,
        "block_bonus": 0.02,
        "time_penalty": -0.001,
        "proximity_bonus": 0.01,
        "proximity_range": 300.0,
        "combo_hit_scale": 0.05,
        "combo_finish_bonus": 0.15,
        "combo_window": 8,
        "shaping_weight": 1.0,
    },
    "checkpointing": {
        "save_dir": "results/models",
        "save_freq": 50_000,
        "log_dir": "results/logs",
    },
}


def load_config(path: str | None) -> dict:
    config = DEFAULT_CONFIG.copy()
    if path and Path(path).exists():
        with open(path) as f:
            user_config = yaml.safe_load(f)
        if user_config:
            for section, values in user_config.items():
                if section in config and isinstance(values, dict):
                    config[section].update(values)
                else:
                    config[section] = values
    return config


def make_env(config: dict) -> TekkenEnv:
    env_cfg = config["environment"]
    reward_cfg = RewardConfig(**config["reward"])
    return TekkenEnv(
        player_idx=env_cfg["player_idx"],
        frame_skip=env_cfg["frame_skip"],
        reward_config=reward_cfg,
        max_steps_per_round=env_cfg["max_steps_per_round"],
        mode=env_cfg.get("mode", "practice"),
    )


def make_vec_env(config: dict):
    """Create a vectorized (optionally frame-stacked) environment."""
    n_stack = config["training"].get("frame_stack", 1)

    vec_env = DummyVecEnv([lambda: Monitor(make_env(config))])

    if n_stack > 1:
        vec_env = VecFrameStack(vec_env, n_stack=n_stack)
        logger.info("Frame stacking enabled: %d frames (obs dim %d → %d)",
                     n_stack, 40, 40 * n_stack)

    return vec_env


def train(config: dict) -> None:
    sys.stdout.reconfigure(line_buffering=True)
    _setup_logging(config["checkpointing"]["log_dir"])

    logger.info("=== Tekken 7 RL Training ===")
    logger.info("Config: %s", config["training"])

    print("Creating environment...", flush=True)
    env = make_vec_env(config)
    train_cfg = config["training"]
    ckpt_cfg = config["checkpointing"]

    total_timesteps = train_cfg["total_timesteps"]
    n_stack = train_cfg.get("frame_stack", 1)

    print("Creating PPO model...", flush=True)
    policy = train_cfg.get("policy", "MlpPolicy")
    model = PPO(
        policy,
        env,
        learning_rate=train_cfg["learning_rate"],
        n_steps=train_cfg["n_steps"],
        batch_size=train_cfg["batch_size"],
        n_epochs=train_cfg["n_epochs"],
        gamma=train_cfg["gamma"],
        clip_range=train_cfg["clip_range"],
        ent_coef=train_cfg["ent_coef"],
        vf_coef=train_cfg["vf_coef"],
        max_grad_norm=train_cfg["max_grad_norm"],
        verbose=1,
        tensorboard_log=ckpt_cfg["log_dir"],
        device=train_cfg["device"],
    )

    from src.input.action_map import NUM_ACTIONS
    obs_dim = 40 * n_stack if n_stack > 1 else 40
    print(f"PPO ({policy}) on device: {model.device}", flush=True)
    print(f"Action space: {NUM_ACTIONS} actions | Obs dim: {obs_dim}"
          f"{f' (frame_stack={n_stack})' if n_stack > 1 else ''}", flush=True)
    print("", flush=True)

    mode = config["environment"].get("mode", "practice")
    print(">>> SWITCH TO TEKKEN NOW! You have 5 seconds. <<<", flush=True)
    if mode == "practice":
        print(">>> Be in Practice Mode with a fight active. <<<", flush=True)
    else:
        print(">>> Start a fight in Arcade / Treasure Battle mode. <<<", flush=True)
    time.sleep(5)

    log_dir = ckpt_cfg["log_dir"]
    callbacks = CallbackList([
        DetailedLoggingCallback(log_dir=log_dir, verbose=1),
        PPOMetricsCallback(log_dir=log_dir, verbose=1),
        WinRateCallback(window_size=100, verbose=1),
        CheckpointCallback(
            save_dir=ckpt_cfg["save_dir"],
            save_freq=ckpt_cfg["save_freq"],
            verbose=1,
        ),
        RewardShapingAnnealCallback(total_timesteps=total_timesteps, verbose=1),
    ])

    logger.info("Starting training for %d timesteps...", total_timesteps)
    model.learn(total_timesteps=total_timesteps, callback=callbacks)

    final_path = Path(ckpt_cfg["save_dir"]) / "tekken_ppo_final"
    model.save(str(final_path))
    logger.info("Training complete. Final model saved to %s", final_path)

    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tekken 7 RL agent")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--resume", type=str, default=None, help="Path to model checkpoint to resume from")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.resume:
        sys.stdout.reconfigure(line_buffering=True)
        _setup_logging(config["checkpointing"]["log_dir"], append=True)
        logger.info("=== Tekken 7 RL Training (RESUMED) ===")
        logger.info("Resuming from checkpoint: %s", args.resume)
        logger.info("Config: %s", config["training"])

        env = make_vec_env(config)
        train_cfg = config["training"]
        ckpt_cfg = config["checkpointing"]

        model = PPO.load(args.resume, env=env)
        # Allow overriding hyperparams from config on resume
        model.learning_rate = train_cfg["learning_rate"]
        model.ent_coef = train_cfg["ent_coef"]
        model.clip_range = train_cfg["clip_range"]

        total = train_cfg["total_timesteps"]

        print(f"Resumed PPO from {args.resume}", flush=True)
        print(f"Continuing for {total} timesteps...", flush=True)
        print(">>> SWITCH TO TEKKEN NOW! You have 5 seconds. <<<", flush=True)
        mode = config["environment"].get("mode", "practice")
        if mode == "practice":
            print(">>> Be in Practice Mode with a fight active. <<<", flush=True)
        time.sleep(5)

        log_dir = ckpt_cfg["log_dir"]
        callbacks = CallbackList([
            DetailedLoggingCallback(log_dir=log_dir, verbose=1, append=True),
            PPOMetricsCallback(log_dir=log_dir, verbose=1, append=True),
            WinRateCallback(window_size=100, verbose=1),
            CheckpointCallback(
                save_dir=ckpt_cfg["save_dir"],
                save_freq=ckpt_cfg["save_freq"],
                verbose=1,
            ),
            RewardShapingAnnealCallback(total_timesteps=total, verbose=1),
        ])

        model.learn(total_timesteps=total, callback=callbacks, reset_num_timesteps=False)

        final_path = Path(ckpt_cfg["save_dir"]) / "tekken_ppo_resumed"
        model.save(str(final_path))
        logger.info("Resumed training complete. Model saved to %s", final_path)
        env.close()
    else:
        train(config)


if __name__ == "__main__":
    main()
