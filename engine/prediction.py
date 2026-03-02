import logging
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Literal

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Structured output of the Prediction Engine."""
    ticker: str
    direction: Literal["up", "down", "neutral"]
    confidence_score: float           # Point estimate probability (e.g. 0.72)
    confidence_interval: list[float]  # 95% CI lower and upper bound (e.g. [0.65, 0.79])
    key_drivers: list[str]            # Human readable explanations of top signals
    temporal_insights: list[dict]     # Flagged moments from TemporalReasoningEngine
    fact_check_alerts: list[dict]     # Contradictions from CrossModalFactChecker
    is_compliant: bool
    market_performance: Optional[dict] = None  # Price movement during the call
    sector_benchmark: float = 0.0             # Average sentiment for the industry


class PredictionEngine:
    """
    Takes the extracted features and temporal pattern insights to predict overall
    market sentiment or stock movement probability, accompanied by uncertainty
    quantification (confidence intervals).

    Feature vector built from:
      - Composite sentiment stats (mean, min, max, final)
      - Hesitation ratio from audio stream
      - Dominant emotion distribution from video stream
      - Number of slide contradictions / fact-check alerts
      - Temporal divergence event count
    """

    def __init__(self, n_bootstrap: int = 500):
        """
        Args:
            n_bootstrap: Number of bootstrap iterations for CI estimation.
        """
        self.n_bootstrap = n_bootstrap

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict_movement(
        self,
        ticker: str,
        sentiment_df: pd.DataFrame,
        temporal_insights: list[dict],
        fact_check_alerts: list[dict],
        is_compliant: bool = True,
    ) -> PredictionResult:
        """
        Synthesizes all signals into a probabilistic stock-movement prediction.

        Returns a PredictionResult dataclass with confidence interval and
        human-readable key drivers.
        """
        logger.info(f"Predicting stock movement for {ticker}")

        feature_vector, driver_notes = self._build_feature_vector(
            sentiment_df, temporal_insights, fact_check_alerts
        )

        # ---- Probabilistic scoring ----------------------------------------
        # In a production system this would be a trained Bayesian Ridge or
        # calibrated XGBoost model.  Here we provide a transparent heuristic
        # that demonstrates the output contract.

        raw_score = self._heuristic_score(feature_vector)          # [-1, 1]
        prob_up = self._score_to_probability(raw_score)           # [0, 1]

        # Bootstrap-based confidence interval
        ci_lower, ci_upper = self._bootstrap_ci(feature_vector, prob_up)

        direction = self._direction(prob_up)

        return PredictionResult(
            ticker=ticker,
            direction=direction,
            confidence_score=round(prob_up, 4),
            confidence_interval=[round(ci_lower, 4), round(ci_upper, 4)],
            key_drivers=driver_notes,
            temporal_insights=temporal_insights,
            fact_check_alerts=fact_check_alerts,
            is_compliant=is_compliant,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_feature_vector(
        self,
        sentiment_df: pd.DataFrame,
        temporal_insights: list[dict],
        fact_check_alerts: list[dict],
    ) -> tuple[dict, list[str]]:
        """Converts raw outputs into a scalar feature dict + driver notes."""
        features: dict = {}
        drivers: list[str] = []

        # 1. Composite sentiment statistics
        if not sentiment_df.empty and "composite_sentiment" in sentiment_df.columns:
            cs = sentiment_df["composite_sentiment"].dropna()
            features["sentiment_mean"] = cs.mean()
            features["sentiment_final"] = cs.iloc[-1] if len(cs) > 0 else 0.0
            features["sentiment_trend"] = cs.iloc[-1] - cs.iloc[0] if len(cs) > 1 else 0.0

            if features["sentiment_mean"] > 0.2:
                drivers.append(f"Overall positive sentiment (mean={features['sentiment_mean']:.2f})")
            elif features["sentiment_mean"] < -0.2:
                drivers.append(f"Overall negative sentiment (mean={features['sentiment_mean']:.2f})")

            if features["sentiment_trend"] > 0.3:
                drivers.append("Sentiment improved significantly during the call")
            elif features["sentiment_trend"] < -0.3:
                drivers.append("Sentiment deteriorated significantly during the call")
        else:
            features["sentiment_mean"] = 0.0
            features["sentiment_final"] = 0.0
            features["sentiment_trend"] = 0.0

        # 2. Audio hesitation ratio
        if not sentiment_df.empty and "audio_is_hesitation" in sentiment_df.columns:
            hesitation_ratio = sentiment_df["audio_is_hesitation"].mean()
            features["hesitation_ratio"] = hesitation_ratio
            if hesitation_ratio > 0.25:
                drivers.append(
                    f"High hesitation detected in CEO speech ({hesitation_ratio:.0%} of call)"
                )
        else:
            features["hesitation_ratio"] = 0.0

        # 3. Temporal divergence events (cross-modal contradictions)
        div_count = len([i for i in temporal_insights if i.get("type") == "Modality Divergence"])
        features["divergence_events"] = div_count
        if div_count > 0:
            drivers.append(
                f"{div_count} moment(s) where positive language contradicted body language/tone"
            )

        # 4. Fact-check contradictions from slide data
        contradictions = [
            a for a in fact_check_alerts if a.get("entailment") == "contradicted"
        ]
        features["contradictions"] = len(contradictions)
        if contradictions:
            drivers.append(
                f"{len(contradictions)} spoken claim(s) contradicted by slide data"
            )

        return features, drivers

    def _heuristic_score(self, features: dict) -> float:
        """
        A weighted linear combination of features producing a score in [-1, 1].
        Positive → bullish, negative → bearish.
        """
        score = (
            0.50 * features.get("sentiment_mean", 0.0)
            + 0.20 * features.get("sentiment_trend", 0.0)
            - 0.15 * features.get("hesitation_ratio", 0.0)
            - 0.10 * min(features.get("divergence_events", 0), 5) / 5
            - 0.05 * min(features.get("contradictions", 0), 5) / 5
        )
        return max(min(score, 1.0), -1.0)

    @staticmethod
    def _score_to_probability(score: float) -> float:
        """Maps a [-1, 1] score to a probability [0.1, 0.9] via sigmoid-like mapping."""
        # Clamp to avoid extreme probs
        return max(0.10, min(0.90, 0.5 + 0.4 * score))

    def _bootstrap_ci(self, features: dict, prob_up: float) -> tuple[float, float]:
        """
        Simple parametric bootstrap: adds Gaussian noise to each feature and
        re-evaluates the score, giving a 95% CI for the predicted probability.
        """
        rng = np.random.default_rng(seed=42)
        boot_probs = []

        for _ in range(self.n_bootstrap):
            noisy_features = {
                k: v + rng.normal(0, 0.05) for k, v in features.items()
            }
            noisy_score = self._heuristic_score(noisy_features)
            boot_probs.append(self._score_to_probability(noisy_score))

        arr = np.array(boot_probs)
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    @staticmethod
    def _direction(prob_up: float) -> Literal["up", "down", "neutral"]:
        if prob_up >= 0.55:
            return "up"
        elif prob_up <= 0.45:
            return "down"
        return "neutral"
