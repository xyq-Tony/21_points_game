from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mc import MonteCarloControl
from qlearning import QLearningAgent
from sarsa import SarsaAgent
from state import (
    BlackjackMDPEnv,
    HIGH_CARD_BASE_RATIO,
    HIGH_CARD_HIGH_THRESHOLD,
    HIGH_CARD_LOW_THRESHOLD,
    load_payload,
    save_payload,
)

OUTPUT_DIR = ROOT_DIR
MC_PATH = OUTPUT_DIR / "mc_qtable.pkl"
QLEARNING_PATH = OUTPUT_DIR / "qlearning_qtable.pkl"
SARSA_PATH = OUTPUT_DIR / "sarsa_qtable.pkl"
REWARD_CURVE_PATH = OUTPUT_DIR / "reward_curve.png"


def _attach_metadata(payload: dict, env: BlackjackMDPEnv) -> dict:
    payload.update(
        {
            "card_sets": env.card_sets,
            "guard": env.guard,
            "base_bet": env.base_bet,
            "initial_chips": env.initial_chips,
            "state_definition": "(player_points, usable_ace, dealer_upcard, stage, high_card_bin)",
            "high_card_base_ratio": HIGH_CARD_BASE_RATIO,
            "high_card_low_threshold": HIGH_CARD_LOW_THRESHOLD,
            "high_card_high_threshold": HIGH_CARD_HIGH_THRESHOLD,
        }
    )
    return payload


def train_mc(episodes: int = 100000, seed: int = 42) -> dict:
    env = BlackjackMDPEnv()
    trainer = MonteCarloControl(gamma=1.0, epsilon=0.1)
    payload = _attach_metadata(trainer.train(env, episodes=episodes, seed=seed), env)
    save_payload(MC_PATH, payload)
    return payload


def train_qlearning(episodes: int = 100000, seed: int = 42) -> dict:
    env = BlackjackMDPEnv()
    trainer = QLearningAgent(alpha=0.05, gamma=1.0, epsilon_start=0.2, epsilon_end=0.02)
    payload = _attach_metadata(trainer.train(env, episodes=episodes, seed=seed), env)
    save_payload(QLEARNING_PATH, payload)
    return payload


def train_sarsa(episodes: int = 100000, seed: int = 42) -> dict:
    env = BlackjackMDPEnv()
    trainer = SarsaAgent(alpha=0.05, gamma=1.0, epsilon_start=0.2, epsilon_end=0.02)
    payload = _attach_metadata(trainer.train(env, episodes=episodes, seed=seed), env)
    save_payload(SARSA_PATH, payload)
    return payload


def maybe_load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return load_payload(path)


def plot_reward_curve() -> None:
    payloads = [
        ("Monte Carlo", maybe_load(MC_PATH)),
        ("Q-learning", maybe_load(QLEARNING_PATH)),
        ("SARSA", maybe_load(SARSA_PATH)),
    ]
    plt.figure(figsize=(10, 6))
    for label, payload in payloads:
        if payload and payload.get("training_rewards"):
            x_axis = [1000 * (index + 1) for index in range(len(payload["training_rewards"]))]
            plt.plot(x_axis, payload["training_rewards"], label=label, linewidth=2)
    plt.xlabel("Episodes")
    plt.ylabel("Average Reward per 1000 Episodes")
    plt.title("BlackJack RL Training Reward Curve")
    plt.grid(True, alpha=0.3)
    handles, _ = plt.gca().get_legend_handles_labels()
    if handles:
        plt.legend()
    plt.tight_layout()
    plt.savefig(REWARD_CURVE_PATH, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL blackjack agents.")
    parser.add_argument("--algo", choices=["mc", "qlearning", "sarsa", "all"], required=True)
    parser.add_argument("--episodes", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.algo in {"mc", "all"}:
        train_mc(episodes=args.episodes, seed=args.seed)
    if args.algo in {"qlearning", "all"}:
        train_qlearning(episodes=args.episodes, seed=args.seed)
    if args.algo in {"sarsa", "all"}:
        train_sarsa(episodes=args.episodes, seed=args.seed)
    plot_reward_curve()


if __name__ == "__main__":
    main()
