import pytest
import pandas as pd
import numpy as np
from engine.prediction import PredictionEngine, PredictionResult

def _make_sentiment_df(mean_val: float, trend: float = 0.0, n: int = 10) -> pd.DataFrame:
    """Helper to generate a synthetic sentiment dataframe."""
    index = pd.timedelta_range(start="0s", periods=n, freq="1s")
    
    values = np.linspace(mean_val - trend / 2, mean_val + trend / 2, n)
    
    df = pd.DataFrame({
        "composite_sentiment": values,
        "audio_is_hesitation": [False] * n,
    }, index=index)
    
    return df


def test_prediction_bullish():
    engine = PredictionEngine(n_bootstrap=50)
    
    # Highly positive sentiment, no issues
    df = _make_sentiment_df(mean_val=0.6, trend=0.2)
    result = engine.predict_movement("AAPL", df, [], [], is_compliant=True)
    
    assert isinstance(result, PredictionResult)
    assert result.direction == "up"
    assert result.confidence_score >= 0.55
    assert result.confidence_interval[0] < result.confidence_score < result.confidence_interval[1]
    assert result.ticker == "AAPL"
    assert result.is_compliant is True


def test_prediction_bearish():
    engine = PredictionEngine(n_bootstrap=50)
    
    # Negative sentiment + hesitation + divergence events
    df = _make_sentiment_df(mean_val=-0.6, trend=-0.2)
    df["audio_is_hesitation"] = True  # 100% hesitation
    
    temporal_insights = [
        {"type": "Modality Divergence", "start_timestamp_s": 5.0, "end_timestamp_s": 10.0, "description": "..."},
        {"type": "Modality Divergence", "start_timestamp_s": 25.0, "end_timestamp_s": 30.0, "description": "..."},
    ]
    fact_alerts = [
        {"entailment": "contradicted", "confidence": 0.9, "reasoning": "Revenue figures don't match slide."}
    ]
    
    result = engine.predict_movement("TSLA", df, temporal_insights, fact_alerts)
    
    assert result.direction == "down"
    assert result.confidence_score <= 0.45
    assert len(result.key_drivers) >= 2
    assert result.ticker == "TSLA"


def test_prediction_neutral():
    engine = PredictionEngine(n_bootstrap=50)
    
    # Flat neutral sentiment
    df = _make_sentiment_df(mean_val=0.0)
    result = engine.predict_movement("MSFT", df, [], [])
    
    assert result.direction == "neutral"
    assert 0.10 <= result.confidence_score <= 0.90


def test_confidence_interval_is_bounded():
    engine = PredictionEngine(n_bootstrap=100)
    df = _make_sentiment_df(mean_val=0.4)
    result = engine.predict_movement("GOOG", df, [], [])
    
    ci_lower, ci_upper = result.confidence_interval
    assert ci_lower < result.confidence_score < ci_upper
    assert ci_lower >= 0.0
    assert ci_upper <= 1.0
