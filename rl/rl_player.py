from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from blackjack import Player, analyze_card
from state import ACT_ACTIONS, FIRST_ACTIONS, extract_state, greedy_action, load_payload


class ClassicalStrategy(Player):
    def __init__(self, id: int):
        super().__init__(id)
        self.reset()

    def reset(self) -> None:
        self.pos = 0
        self.chips = 0
        self.card_sets = 6
        self.my_cards: list[int] = []
        self.my_bet = 0
        self.dealer_upcard = 10

    def act(self, obs):
        stage = obs["stage"]
        if stage == "meta":
            self.pos = obs["position"]
            self.chips = obs["chips"]
            self.card_sets = obs.get("cardsets", 6)
            return None
        if stage == "bet":
            return self.chips if self.chips < 100 else 100
        if stage == "opening":
            self.my_cards = list(obs[self.pos])
            self.my_bet = obs[f"bet_{self.pos}"]
            dealer = obs["dealer"] % 13 + 1
            self.dealer_upcard = 10 if dealer > 10 else dealer
            return None
        if stage == "deck_reset":
            return None
        if stage == "first_act":
            return self._first_act()
        if stage == "act":
            return self._act()
        if stage == "deal":
            self.my_cards.append(obs["card"])
            return None
        if stage == "finish":
            self.chips += obs["chips"]
            return None
        if stage == "dealer_card":
            return None
        raise ValueError(f"Unsupported stage: {stage}")

    def _first_act(self) -> str:
        my_points, _, is_soft, _ = analyze_card(self.my_cards)
        if is_soft:
            if 13 <= my_points <= 18 and 4 <= self.dealer_upcard <= 6:
                return "Double"
            return "Continue"
        if my_points == 9 and 3 <= self.dealer_upcard <= 6:
            return "Double"
        if my_points == 10 and 2 <= self.dealer_upcard <= 9:
            return "Double"
        if my_points == 11 and 2 <= self.dealer_upcard <= 10:
            return "Double"
        if my_points == 16 and self.dealer_upcard in {1, 9, 10}:
            return "Surrender"
        if my_points == 17 and self.dealer_upcard == 1:
            return "Surrender"
        return "Continue"

    def _act(self) -> str:
        my_points, _, is_soft, _ = analyze_card(self.my_cards)
        if is_soft:
            if 19 <= my_points <= 21:
                return "Stand"
            if my_points == 18:
                return "Stand" if 2 <= self.dealer_upcard <= 6 else "Hit"
            return "Hit"
        if 17 <= my_points <= 21:
            return "Stand"
        if 13 <= my_points <= 16:
            return "Stand" if 2 <= self.dealer_upcard <= 6 else "Hit"
        return "Hit"


ClassicalStradegy = ClassicalStrategy


class RLPlayer(Player):
    def __init__(self, id: int, qtable_path: str | Path | None = None, q_table: dict | None = None):
        super().__init__(id)
        self.q_table = {}
        if q_table is not None:
            self.q_table = q_table
        elif qtable_path is not None:
            payload = load_payload(Path(qtable_path))
            self.q_table = payload["q_table"]
        self.fallback = ClassicalStrategy(id)
        self.reset()

    def reset(self) -> None:
        self.fallback.reset()
        self.card_sets = 6
        self.seen_cards: list[int] = []
        self.current_round_opening_seen = False

    def _observe_cards(self, cards: list[int]) -> None:
        self.seen_cards.extend(cards)

    def _update_seen_cards(self, obs) -> None:
        stage = obs["stage"]
        if stage == "meta":
            self.card_sets = obs.get("cardsets", 6)
            return
        if stage == "deck_reset":
            self.seen_cards = []
            self.current_round_opening_seen = False
            return
        if stage == "opening":
            opening_cards: list[int] = []
            for key, value in obs.items():
                if isinstance(key, int):
                    opening_cards.extend(list(value))
            opening_cards.append(obs["dealer"])
            self._observe_cards(opening_cards)
            self.current_round_opening_seen = True
            return
        if stage == "deal":
            self._observe_cards([obs["card"]])
            return
        if stage == "dealer_card":
            dealer_cards = list(obs["card"])
            if dealer_cards:
                self._observe_cards(dealer_cards[1:])

    def _build_state(self, stage: str, obs) -> tuple[int, int, int, int, int]:
        return extract_state(
            self.fallback.my_cards,
            self.fallback.dealer_upcard,
            stage,
            deck=obs.get("deck"),
            seen_cards=self.seen_cards,
            card_sets=self.card_sets,
        )

    def act(self, obs):
        stage = obs["stage"]
        if stage not in {"first_act", "act"}:
            self._update_seen_cards(obs)
            return self.fallback.act(obs)
        state = self._build_state(stage, obs)
        if state not in self.q_table:
            return self.fallback.act(obs)
        action_index = greedy_action(self.q_table[state])
        if stage == "first_act":
            return FIRST_ACTIONS[action_index]
        return ACT_ACTIONS[action_index]
