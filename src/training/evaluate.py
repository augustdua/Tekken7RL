"""
Evaluate a trained Tekken 7 agent by running episodes and reporting statistics.

Usage:
    python -m src.training.evaluate --model results/models/tekken_ppo_final.zip
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
from stable_baselines3 import PPO

from src.env.tekken_env import TekkenEnv
from src.env.reward import RewardConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def evaluate(model_path: str, n_episodes: int = 50, deterministic: bool = True) -> None:
    logger.info("Loading model from %s", model_path)
    env = TekkenEnv()
    model = PPO.load(model_path, env=env)

    wins = 0
    losses = 0
    rewards = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0.0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated

        rewards.append(episode_reward)
        p1_hp = info.get("p1_health", 0)
        p2_hp = info.get("p2_health", 0)

        if p2_hp <= 0 and p1_hp > 0:
            wins += 1
            result = "WIN"
        elif p1_hp <= 0:
            losses += 1
            result = "LOSS"
        else:
            result = "TIMEOUT"

        logger.info(
            "Episode %d/%d: %s | Reward: %.3f | P1 HP: %d | P2 HP: %d",
            ep + 1, n_episodes, result, episode_reward, p1_hp, p2_hp,
        )

    env.close()

    logger.info("=" * 50)
    logger.info("Results over %d episodes:", n_episodes)
    logger.info("  Win rate:    %.1f%%", 100 * wins / n_episodes)
    logger.info("  Loss rate:   %.1f%%", 100 * losses / n_episodes)
    logger.info("  Avg reward:  %.3f", np.mean(rewards))
    logger.info("  Std reward:  %.3f", np.std(rewards))
    logger.info("  Max reward:  %.3f", np.max(rewards))
    logger.info("  Min reward:  %.3f", np.min(rewards))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Tekken 7 agent")
    parser.add_argument("--model", type=str, required=True, help="Path to model .zip")
    parser.add_argument("--episodes", type=int, default=50, help="Number of evaluation episodes")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic policy")
    args = parser.parse_args()

    evaluate(args.model, n_episodes=args.episodes, deterministic=not args.stochastic)


if __name__ == "__main__":
    main()
