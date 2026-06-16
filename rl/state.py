from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from blackjack import Deck, analyze_card

State = tuple[int, int, int, int, int]
QTable = dict[State, np.ndarray]

FIRST_ACT_STAGE = 0
ACT_STAGE = 1

HIGH_CARD_BASE_RATIO = 20 / 52
HIGH_CARD_LOW_THRESHOLD = HIGH_CARD_BASE_RATIO - 0.03
HIGH_CARD_HIGH_THRESHOLD = HIGH_CARD_BASE_RATIO + 0.03
HIGH_CARD_BIN_LABELS = {
    0: "low",
    1: "mid",
    2: "high",
}

FIRST_ACTIONS = {
    0: "Continue",
    1: "Double",
    2: "Surrender",
}
ACT_ACTIONS = {
    0: "Hit",
    1: "Stand",
}
FIRST_ACTION_TO_INDEX = {value: key for key, value in FIRST_ACTIONS.items()}
ACT_ACTION_TO_INDEX = {value: key for key, value in ACT_ACTIONS.items()}
HIGH_CARD_MASK = np.array([(index % 13 == 0) or (index % 13 >= 9) for index in range(52)], dtype=bool)


@dataclass
class EpisodeSummary:
    reward: int
    outcome: str
    win: bool
    lose: bool
    tie: bool
    blackjack: bool
    burst: bool
    surrender: bool


def stage_to_index(stage: str | int) -> int:
    if stage in ("first_act", FIRST_ACT_STAGE):
        return FIRST_ACT_STAGE
    if stage in ("act", ACT_STAGE):
        return ACT_STAGE
    raise ValueError(f"Unsupported stage: {stage}")


def dealer_card_value(card: int) -> int:
    point = card % 13 + 1
    return 10 if point > 10 else point


def high_card_ratio_to_bin(ratio: float) -> int:
    if ratio < HIGH_CARD_LOW_THRESHOLD:
        return 0
    if ratio > HIGH_CARD_HIGH_THRESHOLD:
        return 2
    return 1


def build_full_shoe_counts(card_sets: int) -> np.ndarray:
    return np.full((52,), card_sets, dtype=np.int32)


def estimate_remaining_counts(seen_cards: list[int], card_sets: int) -> np.ndarray:
    counts = build_full_shoe_counts(card_sets)
    for card in seen_cards:
        if counts[card] > 0:
            counts[card] -= 1
    return counts


def shoe_high_card_stats(
    deck: Deck | None = None,
    seen_cards: list[int] | None = None,
    card_sets: int = 6,
) -> tuple[float, int]:
    if deck is not None:
        counts = deck.card_count.astype(np.int32, copy=False)
        remains = int(deck.remains)
    else:
        counts = estimate_remaining_counts(seen_cards or [], card_sets)
        remains = int(counts.sum())
    if remains <= 0:
        return HIGH_CARD_BASE_RATIO, 1
    ratio = float(counts[HIGH_CARD_MASK].sum()) / float(remains)
    return ratio, high_card_ratio_to_bin(ratio)


def extract_state(
    player_cards: list[int] | tuple[int, ...],
    dealer_upcard: int,
    stage: str | int,
    deck: Deck | None = None,
    seen_cards: list[int] | None = None,
    card_sets: int = 6,
) -> State:
    player_points, _, usable_ace, _ = analyze_card(list(player_cards))
    _, high_card_bin = shoe_high_card_stats(deck=deck, seen_cards=seen_cards, card_sets=card_sets)
    return (
        int(player_points),
        int(usable_ace),
        int(dealer_card_value(dealer_upcard)),
        int(stage_to_index(stage)),
        int(high_card_bin),
    )


def action_count(stage: str | int) -> int:
    return 3 if stage_to_index(stage) == FIRST_ACT_STAGE else 2


def ensure_q_entry(q_table: QTable, state: State) -> np.ndarray:
    values = q_table.get(state)
    if values is None:
        values = np.zeros((action_count(state[3]),), dtype=np.float64)
        q_table[state] = values
    return values


def greedy_action(values: np.ndarray) -> int:
    best_value = np.max(values)
    best_actions = np.flatnonzero(np.isclose(values, best_value))
    return int(np.random.choice(best_actions))


def epsilon_greedy_action(q_table: QTable, state: State, epsilon: float) -> int:
    values = ensure_q_entry(q_table, state)
    if np.random.random() < epsilon:
        return int(np.random.randint(len(values)))
    return greedy_action(values)


def clamp_first_action(action: str | None) -> str:
    if action in FIRST_ACTION_TO_INDEX:
        return str(action)
    return "Continue"


def clamp_act_action(action: str | None) -> str:
    if action in ACT_ACTION_TO_INDEX:
        return str(action)
    return "Stand"


def save_payload(path: Path, payload: dict) -> None:
    with path.open("wb") as file:
        pickle.dump(payload, file)


def load_payload(path: Path) -> dict:
    with path.open("rb") as file:
        payload = pickle.load(file)
    if isinstance(payload, dict) and "q_table" in payload:
        return payload
    return {"q_table": payload}


class BlackjackMDPEnv:
    def __init__(
        self,
        card_sets: int = 6,
        initial_chips: int = 1000,
        base_bet: int = 100,
        guard: int = 60,
    ):
        self.card_sets = card_sets
        self.initial_chips = initial_chips
        self.base_bet = base_bet
        self.guard = guard
        self.deck = Deck(card_sets)
        self._shoe_ready = False
        self.shoe_reset = False
        self.summary = EpisodeSummary(0, "tie", False, False, True, False, False, False)
        self.done = True

    def _maybe_reset_shoe(self) -> None:
        needs_reset = (not self._shoe_ready) or self.deck.remains <= self.guard
        if needs_reset:
            self.deck.reset()
            self._shoe_ready = True
        self.shoe_reset = needs_reset

    def reset(self, bet: int | None = None) -> tuple[State | None, int, bool, dict]:
        self._maybe_reset_shoe()
        self.bet = int(self.base_bet if bet is None else bet)
        self.bet = max(1, min(self.bet, self.initial_chips))
        self.player_cards = [self.deck.deal(), self.deck.deal()]
        self.dealer_open_card = self.deck.deal()
        self.dealer_hidden_card = self.deck.deal()
        self.dealer_cards = [self.dealer_open_card, self.dealer_hidden_card]
        self.current_stage = FIRST_ACT_STAGE
        self.done = False
        self.last_drawn_card = None
        self._player_blackjack_initial = analyze_card(self.player_cards)[3]
        _, _, _, dealer_blackjack = analyze_card(self.dealer_cards)
        if dealer_blackjack:
            reward = 0 if self._player_blackjack_initial else -self.bet
            self._finalize(reward=reward, outcome="DealerBlackJack", burst=False, surrender=False)
            return None, reward, True, self.info()
        return self.current_state(), 0, False, self.info()

    def current_state(self) -> State:
        return extract_state(
            self.player_cards,
            self.dealer_open_card,
            self.current_stage,
            deck=self.deck,
            card_sets=self.card_sets,
        )

    def step(self, action_index: int) -> tuple[State | None, int, bool, dict]:
        if self.done:
            raise RuntimeError("Episode is already finished.")
        self.last_drawn_card = None
        if self.current_stage == FIRST_ACT_STAGE:
            return self._step_first_act(int(action_index))
        return self._step_act(int(action_index))

    def _step_first_act(self, action_index: int) -> tuple[State | None, int, bool, dict]:
        if action_index == FIRST_ACTION_TO_INDEX["Double"]:
            self.bet *= 2
            self.last_drawn_card = self.deck.deal()
            self.player_cards.append(self.last_drawn_card)
            _, not_burst, _, _ = analyze_card(self.player_cards)
            if not not_burst:
                self._finalize(reward=-self.bet, outcome="Burst", burst=True, surrender=False)
                return None, self.summary.reward, True, self.info()
            return self._resolve_vs_dealer()
        if action_index == FIRST_ACTION_TO_INDEX["Surrender"]:
            reward = -(self.bet // 2)
            self._finalize(reward=reward, outcome="Surrender", burst=False, surrender=True)
            return None, reward, True, self.info()
        self.current_stage = ACT_STAGE
        return self.current_state(), 0, False, self.info()

    def _step_act(self, action_index: int) -> tuple[State | None, int, bool, dict]:
        if action_index == ACT_ACTION_TO_INDEX["Hit"]:
            self.last_drawn_card = self.deck.deal()
            self.player_cards.append(self.last_drawn_card)
            _, not_burst, _, _ = analyze_card(self.player_cards)
            if not not_burst:
                self._finalize(reward=-self.bet, outcome="Burst", burst=True, surrender=False)
                return None, self.summary.reward, True, self.info()
            return self.current_state(), 0, False, self.info()
        return self._resolve_vs_dealer()

    def _resolve_vs_dealer(self) -> tuple[State | None, int, bool, dict]:
        dealer_points, dealer_not_burst = self._dealer_turn()
        player_points, _, _, player_blackjack = analyze_card(self.player_cards)
        if player_blackjack:
            reward = int(1.5 * self.bet)
            self._finalize(reward=reward, outcome="Win", burst=False, surrender=False)
            return None, reward, True, self.info()
        if (not dealer_not_burst) or player_points > dealer_points:
            self._finalize(reward=self.bet, outcome="Win", burst=False, surrender=False)
            return None, self.summary.reward, True, self.info()
        if player_points == dealer_points:
            self._finalize(reward=0, outcome="tie", burst=False, surrender=False)
            return None, 0, True, self.info()
        self._finalize(reward=-self.bet, outcome="Lost", burst=False, surrender=False)
        return None, self.summary.reward, True, self.info()

    def _dealer_turn(self) -> tuple[int, bool]:
        points, not_burst, _, _ = analyze_card(self.dealer_cards)
        while points < 17:
            self.dealer_cards.append(self.deck.deal())
            points, not_burst, _, _ = analyze_card(self.dealer_cards)
        return int(points), bool(not_burst)

    def _finalize(self, reward: int, outcome: str, burst: bool, surrender: bool) -> None:
        self.done = True
        win = outcome == "Win"
        tie = outcome == "tie" or (outcome == "DealerBlackJack" and self._player_blackjack_initial)
        lose = outcome in {"Lost", "Burst", "Surrender"} or (
            outcome == "DealerBlackJack" and not self._player_blackjack_initial
        )
        self.summary = EpisodeSummary(
            reward=int(reward),
            outcome=outcome,
            win=win,
            lose=lose,
            tie=tie,
            blackjack=bool(self._player_blackjack_initial),
            burst=bool(burst),
            surrender=bool(surrender),
        )

    def info(self) -> dict:
        high_card_ratio, high_card_bin = shoe_high_card_stats(deck=self.deck, card_sets=self.card_sets)
        return {
            "reward": self.summary.reward,
            "outcome": self.summary.outcome,
            "burst": self.summary.burst,
            "surrender": self.summary.surrender,
            "blackjack": self.summary.blackjack,
            "win": self.summary.win,
            "lose": self.summary.lose,
            "tie": self.summary.tie,
            "drawn_card": self.last_drawn_card,
            "player_cards": list(self.player_cards),
            "dealer_cards": list(self.dealer_cards),
            "bet": int(self.bet),
            "shoe_reset": bool(self.shoe_reset),
            "high_card_ratio": float(high_card_ratio),
            "high_card_bin": int(high_card_bin),
            "deck_richness": HIGH_CARD_BIN_LABELS[high_card_bin],
        }


def simulate_player_round(env: BlackjackMDPEnv, player_factory: Callable[[], object]) -> EpisodeSummary:
    player = player_factory()
    player.reset()
    player.act(
        {
            "stage": "meta",
            "position": 0,
            "chips": env.initial_chips,
            "cardsets": env.card_sets,
        }
    )
    bet = player.act({"stage": "bet", "last_round_history": {}})
    _, reward, done, info = env.reset(bet)
    if info["shoe_reset"]:
        player.act({"stage": "deck_reset"})
    player.act(
        {
            "stage": "opening",
            0: tuple(env.player_cards),
            "bet_0": env.bet,
            "dealer": env.dealer_open_card,
        }
    )
    if done:
        player.act({"stage": "dealer_card", "card": list(env.dealer_cards)})
        player.act({"stage": "finish", "chips": reward, "state": info["outcome"]})
        return env.summary

    first_action = clamp_first_action(
        player.act(
            {
                "stage": "first_act",
                "history": {},
                "deck": env.deck,
                "high_card_ratio": info["high_card_ratio"],
                "high_card_bin": info["high_card_bin"],
            }
        )
    )
    _, reward, done, info = env.step(FIRST_ACTION_TO_INDEX[first_action])
    if info["drawn_card"] is not None:
        player.act({"stage": "deal", "card": info["drawn_card"]})
    if done:
        if info["outcome"] not in {"Burst", "Surrender"}:
            player.act({"stage": "dealer_card", "card": list(env.dealer_cards)})
        player.act({"stage": "finish", "chips": reward, "state": info["outcome"]})
        return env.summary

    while True:
        act_action = clamp_act_action(
            player.act(
                {
                    "stage": "act",
                    "deck": env.deck,
                    "high_card_ratio": info["high_card_ratio"],
                    "high_card_bin": info["high_card_bin"],
                }
            )
        )
        _, reward, done, info = env.step(ACT_ACTION_TO_INDEX[act_action])
        if info["drawn_card"] is not None:
            player.act({"stage": "deal", "card": info["drawn_card"]})
        if done:
            if info["outcome"] != "Burst":
                player.act({"stage": "dealer_card", "card": list(env.dealer_cards)})
            player.act({"stage": "finish", "chips": reward, "state": info["outcome"]})
            return env.summary
