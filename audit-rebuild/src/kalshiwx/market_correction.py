"""Decision-time market-aware probability correction."""

from __future__ import annotations

from datetime import date
import math
from typing import Iterable

import numpy as np

from .experiment_calibration import normalize_probabilities
from .locations import LOCATIONS
from .profitability import settled_yes


def _logit(value: float) -> float:
    value = min(1.0 - 1e-6, max(1e-6, float(value)))
    return math.log(value / (1.0 - value))


def market_features(event: dict, record: dict) -> list[float]:
    row = event["row"]
    ticker = record["market"]["ticker"]
    model_probability = event["model_probabilities"][ticker]
    market_probability = event["market_probabilities"][ticker]
    quote = record["quote"]
    yes_ask = float(quote["yes_ask"])
    yes_bid = 1.0 - float(quote["no_ask"])
    day = date.fromisoformat(row.date).timetuple().tm_yday
    angle = 2.0 * math.pi * day / 365.25
    site_one_hot = [float(row.site == site) for site in LOCATIONS]
    strike = record["market"].get("strike_type")
    return [
        _logit(model_probability),
        _logit(market_probability),
        _logit(model_probability) - _logit(market_probability),
        yes_ask - yes_bid,
        yes_ask,
        event["distribution_mean_f"] - row.baseline,
        event["distribution_sigma_f"],
        math.sin(angle),
        math.cos(angle),
        float(row.kind == "low"),
        float(strike == "less"),
        float(strike == "between"),
        float(strike == "greater"),
        *site_one_hot,
    ]


class MarketProbabilityCorrector:
    """Logistic correction using only information available at decision time."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)

    def fit(self, events: Iterable[dict]) -> "MarketProbabilityCorrector":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        features = []
        outcomes = []
        event_count = 0
        for event in events:
            event_count += 1
            for record in event["records"]:
                outcome, _source = settled_yes(record["market"], event["row"].actual)
                if outcome is None:
                    continue
                features.append(market_features(event, record))
                outcomes.append(int(outcome))
        if event_count < 20 or len(set(outcomes)) < 2:
            raise ValueError("market correction needs at least twenty events and both outcomes")
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.5,
                max_iter=2000,
                random_state=self.seed,
            ),
        )
        self.model.fit(np.asarray(features, dtype=np.float32), outcomes)
        self.training_events = event_count
        self.training_contracts = len(outcomes)
        return self

    def predict_event(self, event: dict) -> dict[str, float]:
        records = event["records"]
        features = np.asarray(
            [market_features(event, record) for record in records],
            dtype=np.float32,
        )
        probabilities = self.model.predict_proba(features)[:, 1]
        return normalize_probabilities({
            record["market"]["ticker"]: float(probability)
            for record, probability in zip(records, probabilities, strict=True)
        })
