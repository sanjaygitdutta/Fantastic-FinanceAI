import pytest
import pandas as pd
import numpy as np
from engine.temporal_reasoning import TemporalReasoningEngine

def test_temporal_reasoning_sentiment_curve():
    engine = TemporalReasoningEngine(window_size_s=2)
    
    # Create a mock fused dataframe indexed by timedelta
    index = pd.timedelta_range(start="0s", periods=5, freq="1s")
    
    data = {
        "text_text": ["", "strong growth", "strong growth", "headwinds ahead", "missed targets"],
        "audio_is_hesitation": [False, False, True, True, False],
        "video_dominant_emotion": ["neutral", "happy", "fear", "sad", "angry"]
    }
    fused_df = pd.DataFrame(data, index=index)
    
    # Run tracing
    sentiment_df = engine.track_sentiment_curve(fused_df)
    
    assert "composite_sentiment" in sentiment_df.columns
    assert "text_sentiment_smooth" in sentiment_df.columns
    
    # At t=1s (strong growth, happy): Sentiment should be strongly positive
    assert sentiment_df.loc[pd.Timedelta("1s"), "text_sentiment_raw"] > 0
    assert sentiment_df.loc[pd.Timedelta("1s"), "video_sentiment_raw"] == 0.8
    assert sentiment_df.loc[pd.Timedelta("1s"), "composite_sentiment"] > 0
    
    # At t=4s (missed targets, angry): Sentiment should be strongly negative
    assert sentiment_df.loc[pd.Timedelta("4s"), "text_sentiment_raw"] < 0
    assert sentiment_df.loc[pd.Timedelta("4s"), "video_sentiment_raw"] < 0
    assert sentiment_df.loc[pd.Timedelta("4s"), "composite_sentiment"] < 0

def test_temporal_reasoning_insights():
    engine = TemporalReasoningEngine(window_size_s=1)
    
    # Setup a divergence scenario: Positive text, but fearful video
    index = pd.timedelta_range(start="0s", periods=3, freq="1s")
    
    # Smooth columns directly for the insight test
    data = {
        "text_sentiment_smooth": [0.5, 0.6, 0.5], # Highly positive
        "video_sentiment_smooth": [-0.6, -0.7, -0.6], # Highly negative
        "audio_tension_smooth": [0.0, 0.0, 0.0]
    }
    sentiment_df = pd.DataFrame(data, index=index)
    
    insights = engine.extract_temporal_insights(sentiment_df)
    
    assert len(insights) == 1
    assert insights[0]["type"] == "Modality Divergence"
    assert insights[0]["start_timestamp_s"] == 0.0
    assert insights[0]["end_timestamp_s"] == 2.0
