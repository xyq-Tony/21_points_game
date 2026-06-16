from __future__ import annotations

from collections import defaultdict

import numpy as np

from state import BlackjackMDPEnv, QTable, ensure_q_entry, epsilon_greedy_action


class MonteCarloControl:
    def __init__(self, gamma: float = 1.0, epsilon: float = 0.1):
        self.gamma = gamma
        self.epsilon = epsilon

    def train(self, env: BlackjackMDPEnv, episodes: int, seed: int) -> dict:
        np.random.seed(seed)
        q_table: QTable = {}
        returns: dict[tuple, list[float]] = defaultdict(list)
        reward_curve: list[float] = []
        reward_window: list[int] = []

        for episode_index in range(episodes):
            episode: list[tuple] = []
            state, reward, done, _ = env.reset()

            while not done and state is not None:
                action = epsilon_greedy_action(q_table, state, self.epsilon)
                next_state, reward, done, _ = env.step(action)
                episode.append((state, action, reward))
                state = next_state

            if episode:
                g_return = 0.0
                returns_by_step: list[float] = []
                for state, action, reward in reversed(episode):
                    g_return = self.gamma * g_return + reward
                    returns_by_step.append(g_return)
                returns_by_step.reverse()

                visited: set[tuple] = set()
                for (state, action, _), g_return in zip(episode, returns_by_step):
                    state_action = (state, action)
                    if state_action in visited:
                        continue
                    visited.add(state_action)
                    returns[state_action].append(g_return)
                    q_values = ensure_q_entry(q_table, state)
                    q_values[action] = float(np.mean(returns[state_action]))

            reward_window.append(int(env.summary.reward))

            if (episode_index + 1) % 1000 == 0:
                reward_curve.append(float(np.mean(reward_window)))
                reward_window = []

        return {
            "algo": "mc",
            "q_table": q_table,
            "training_rewards": reward_curve,
            "episodes": episodes,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "seed": seed,
        }
