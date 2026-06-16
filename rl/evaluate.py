from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from report_generator import generate_latex_report, generate_markdown_report
from rl_player import ClassicalStrategy, RLPlayer
from state import BlackjackMDPEnv, EpisodeSummary, load_payload, simulate_player_round

OUTPUT_DIR = ROOT_DIR
RESULTS_PATH = OUTPUT_DIR / "results.csv"
REPORT_PATH = OUTPUT_DIR / "report.md"
LATEX_REPORT_PATH = OUTPUT_DIR / "RL_Course_Report.tex"
REWARD_CURVE_PATH = OUTPUT_DIR / "reward_curve.png"
MC_PATH = OUTPUT_DIR / "mc_qtable.pkl"
QLEARNING_PATH = OUTPUT_DIR / "qlearning_qtable.pkl"
SARSA_PATH = OUTPUT_DIR / "sarsa_qtable.pkl"
LEGACY_BASELINE_RESULTS = {
    "ClassicalStrategy": {"strategy": "ClassicalStrategy", "average_reward": "0.035"},
    "MC Player": {"strategy": "MC Player", "average_reward": "-5.645"},
    "Q-learning Player": {"strategy": "Q-learning Player", "average_reward": "-6.43"},
}


def evaluate_strategy(name: str, player_factory, rounds: int, seed: int) -> dict:
    np.random.seed(seed)
    env = BlackjackMDPEnv()
    summaries: list[EpisodeSummary] = []
    for _ in range(rounds):
        summaries.append(simulate_player_round(env, player_factory))

    rewards = np.array([summary.reward for summary in summaries], dtype=np.float64)
    return {
        "strategy": name,
        "average_reward": float(np.mean(rewards)),
        "win_rate": float(np.mean([summary.win for summary in summaries])),
        "lose_rate": float(np.mean([summary.lose for summary in summaries])),
        "tie_rate": float(np.mean([summary.tie for summary in summaries])),
        "blackjack_rate": float(np.mean([summary.blackjack for summary in summaries])),
        "burst_rate": float(np.mean([summary.burst for summary in summaries])),
        "surrender_rate": float(np.mean([summary.surrender for summary in summaries])),
        "reward_std": float(np.std(rewards)),
    }


def save_results(rows: list[dict], path: Path) -> None:
    headers = [
        "strategy",
        "average_reward",
        "win_rate",
        "lose_rate",
        "tie_rate",
        "blackjack_rate",
        "burst_rate",
        "surrender_rate",
        "reward_std",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_previous_results(path: Path) -> dict[str, dict] | None:
    if not path.exists():
        return LEGACY_BASELINE_RESULTS
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    if not rows:
        return LEGACY_BASELINE_RESULTS
    mapped = {row["strategy"]: row for row in rows}
    if "SARSA Player" in mapped:
        return LEGACY_BASELINE_RESULTS
    return mapped


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate blackjack strategies.")
    parser.add_argument("--rounds", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not MC_PATH.exists() or not QLEARNING_PATH.exists() or not SARSA_PATH.exists():
        raise FileNotFoundError("Please run training for mc, qlearning, and sarsa first.")

    previous_results = load_previous_results(RESULTS_PATH)
    mc_payload = load_payload(MC_PATH)
    qlearning_payload = load_payload(QLEARNING_PATH)
    sarsa_payload = load_payload(SARSA_PATH)

    results = [
        evaluate_strategy("ClassicalStrategy", lambda: ClassicalStrategy(0), args.rounds, args.seed),
        evaluate_strategy("MC Player", lambda: RLPlayer(0, q_table=mc_payload["q_table"]), args.rounds, args.seed),
        evaluate_strategy("Q-learning Player", lambda: RLPlayer(0, q_table=qlearning_payload["q_table"]), args.rounds, args.seed),
        evaluate_strategy("SARSA Player", lambda: RLPlayer(0, q_table=sarsa_payload["q_table"]), args.rounds, args.seed),
    ]
    save_results(results, RESULTS_PATH)
    generate_markdown_report(
        results=results,
        output_path=REPORT_PATH,
        mc_payload=mc_payload,
        qlearning_payload=qlearning_payload,
        sarsa_payload=sarsa_payload,
        train_episodes=int(mc_payload.get("episodes", 100000)),
        eval_rounds=args.rounds,
        seed=args.seed,
        previous_results=previous_results,
    )
    generate_latex_report(
        results=results,
        output_path=LATEX_REPORT_PATH,
        reward_curve_path=REWARD_CURVE_PATH,
        mc_payload=mc_payload,
        qlearning_payload=qlearning_payload,
        sarsa_payload=sarsa_payload,
        train_episodes=int(mc_payload.get("episodes", 100000)),
        eval_rounds=args.rounds,
        seed=args.seed,
        previous_results=previous_results,
    )


if __name__ == "__main__":
    main()
