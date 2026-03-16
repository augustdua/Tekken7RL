"""
Human vs Agent mode: watch the trained agent play in real-time.

Supports both standard PPO and Recurrent PPO (LSTM) models.

Usage:
    python -m src.training.play --model results/models/tekken_ppo_final.zip
    python -m src.training.play --model results/models/tekken_ppo_final.zip --recurrent
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np
from stable_baselines3 import PPO

from src.env.tekken_env import TekkenEnv
from src.input.action_map import ACTIONS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def play(model_path: str, n_rounds: int = 10, slow_factor: float = 1.0,
         recurrent: bool = False) -> None:
    """
    Run the agent in real-time against whatever opponent is in the game.
    The human controls P2 via a real controller; the agent controls P1 via virtual gamepad.
    """
    logger.info("Loading model from %s (recurrent=%s)", model_path, recurrent)
    env = TekkenEnv(frame_skip=6)

    if recurrent:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(model_path, env=env)
    else:
        model = PPO.load(model_path, env=env)

    for rnd in range(n_rounds):
        logger.info("--- Round %d/%d ---", rnd + 1, n_rounds)
        obs, info = env.reset()
        done = False
        step = 0

        # For recurrent models, track LSTM states
        lstm_states = None
        episode_start = np.ones((1,), dtype=bool)

        while not done:
            if recurrent:
                action, lstm_states = model.predict(
                    obs, state=lstm_states, episode_start=episode_start,
                    deterministic=True,
                )
                episode_start = np.zeros((1,), dtype=bool)
            else:
                action, _ = model.predict(obs, deterministic=True)

            action_name = ACTIONS[int(action)].name

            obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            step += 1

            if step % 10 == 0:
                p1_hp = info.get("p1_health", "?")
                p2_hp = info.get("p2_health", "?")
                logger.info(
                    "  Step %d: action=%s | P1=%s P2=%s | reward=%.3f",
                    step, action_name, p1_hp, p2_hp, reward,
                )

            if slow_factor > 1.0:
                time.sleep((slow_factor - 1.0) * env.frame_skip / 60.0)

        p1_hp = info.get("p1_health", 0)
        p2_hp = info.get("p2_health", 0)
        result = "AGENT WINS" if p2_hp <= 0 else "AGENT LOSES" if p1_hp <= 0 else "TIMEOUT"
        logger.info("  Result: %s (P1=%d, P2=%d)", result, p1_hp, p2_hp)

    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch trained agent play Tekken 7")
    parser.add_argument("--model", type=str, required=True, help="Path to model .zip")
    parser.add_argument("--rounds", type=int, default=10, help="Number of rounds")
    parser.add_argument("--slow", type=float, default=1.0, help="Slow-motion factor (1.0 = normal)")
    parser.add_argument("--recurrent", action="store_true", help="Use RecurrentPPO (LSTM) model")
    args = parser.parse_args()

    play(args.model, n_rounds=args.rounds, slow_factor=args.slow, recurrent=args.recurrent)


if __name__ == "__main__":
    main()
