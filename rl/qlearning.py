from __future__ import annotations

import numpy as np

from state import BlackjackMDPEnv, QTable, ensure_q_entry, epsilon_greedy_action


class QLearningAgent:
    def __init__(
        self,
        alpha: float = 0.05,
        gamma: float = 1.0,
        epsilon_start: float = 0.2,
        epsilon_end: float = 0.02,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end

    def epsilon_at(self, episode_index: int, episodes: int) -> float:
        if episodes <= 1:
            return self.epsilon_end
        ratio = episode_index / (episodes - 1)
        return self.epsilon_start + ratio * (self.epsilon_end - self.epsilon_start)

    def train(self, env: BlackjackMDPEnv, episodes: int, seed: int) -> dict:
        np.random.seed(seed)
        q_table: QTable = {}
        reward_curve: list[float] = []
        reward_window: list[int] = []

        for episode_index in range(episodes):
            epsilon = self.epsilon_at(episode_index, episodes)
            state, reward, done, _ = env.reset()

            while not done and state is not None:
                action = epsilon_greedy_action(q_table, state, epsilon)
                current_values = ensure_q_entry(q_table, state)
                next_state, reward, done, _ = env.step(action)
                target = float(reward)
                if not done and next_state is not None:
                    target += self.gamma * float(np.max(ensure_q_entry(q_table, next_state)))
                current_values[action] += self.alpha * (target - current_values[action])
                state = next_state

            reward_window.append(int(env.summary.reward))

            if (episode_index + 1) % 1000 == 0:
                reward_curve.append(float(np.mean(reward_window)))
                reward_window = []

        return {
            "algo": "qlearning",
            "q_table": q_table,
            "training_rewards": reward_curve,
            "episodes": episodes,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "seed": seed,
        }
