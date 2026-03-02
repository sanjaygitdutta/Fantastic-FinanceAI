import pytest
import pandas as pd
from engine.fusion import MultimodalFusion

def test_multimodal_fusion_alignment():
    fusion_engine = MultimodalFusion(frequency="1s")
    
    # Mock Audio (e.g., tone metrics every ~0.5s)
    audio_data = {
        "timestamp_s": [0.1, 0.6, 1.2, 1.8, 2.5],
        "hesitation_score": [0.1, 0.2, 0.8, 0.9, 0.1],
        "tone": ["neutral", "neutral", "negative", "negative", "neutral"]
    }
    audio_df = pd.DataFrame(audio_data)

    # Mock Text (e.g., words spoken at specific times)
    text_data = {
        "timestamp_s": [0.5, 1.0, 1.5, 2.0],
        "word": ["Welcome", "to", "Q3", "earnings"],
        "speaker": ["CEO", "CEO", "CEO", "CEO"]
    }
    text_df = pd.DataFrame(text_data)

    # Mock Slide (slide changes at 0s and 2s)
    slide_data = {
        "timestamp_s": [0.0, 2.0],
        "slide_num": [1, 2],
        "has_chart": [False, True]
    }
    slide_df = pd.DataFrame(slide_data)
    
    aligned_df = fusion_engine.align_streams(
        duration_seconds=3, 
        audio_df=audio_df, 
        text_df=text_df, 
        slide_df=slide_df
    )
    
    # Check that master timeline was created for 0s, 1s, 2s, 3s
    assert len(aligned_df) == 4
    
    # Check 1s marker
    idx_1s = pd.Timedelta("1s")
    row_1s = aligned_df.loc[idx_1s]
    
    # Audio at 1s should be snapped backward to the 0.6s event
    assert row_1s["audio_hesitation_score"] == 0.2
    
    # Text at 1s should be snapped backward to 1.0s event
    assert row_1s["text_word"] == "to"
    
    # Slide at 1s should be slide 1 (from 0.0s), thanks to ffill or merge_asof backward
    assert row_1s["slide_slide_num"] == 1.0
    
    # Check 2s marker
    idx_2s = pd.Timedelta("2s")
    row_2s = aligned_df.loc[idx_2s]
    
    # Audio at 2s snapped to 1.8s
    assert row_2s["audio_tone"] == "negative"
    # Slide at 2s snapped to 2.0s precisely
    assert row_2s["slide_slide_num"] == 2.0
    assert row_2s["slide_has_chart"] == True
