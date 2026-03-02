import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from core.transcript_processor import TranscriptProcessor

@patch('core.transcript_processor.logger')
def test_transcript_processor_transcribe(mock_logger):
    # We mock the whisper load and transcribe to avoid needing the actual model 
    # and large weights during basic unit testing
    processor = TranscriptProcessor()
    
    mock_model = MagicMock()
    mock_model.transcribe.return_value = {
        "text": " Welcome to the Q3 earnings call.",
        "segments": [
            {"start": 0.0, "end": 1.5, "text": " Welcome", "id": 0},
            {"start": 1.5, "end": 2.2, "text": " to the", "id": 1},
            {"start": 2.2, "end": 4.0, "text": " Q3 earnings call.", "id": 2}
        ]
    }
    
    # Inject the mock model
    processor._model = mock_model
    
    # Process
    df = processor.transcribe("dummy_audio.wav")
    
    # Assertions
    assert len(df) == 3
    assert df.iloc[0]["timestamp_s"] == 0.0
    assert df.iloc[0]["text"] == "Welcome"
    assert df.iloc[2]["end_timestamp_s"] == 4.0
    assert df.iloc[2]["text"] == "Q3 earnings call."

def test_transcript_processor_extract_claims():
    processor = TranscriptProcessor()
    
    # Mock some transcribed data
    df = pd.DataFrame([
        {"timestamp_s": 10.5, "text": "Our revenue grew by fifteen percent this year."},
        {"timestamp_s": 15.0, "text": "We are very proud of this growth."}
    ])
    
    claims = processor.extract_claims(df)
    
    assert len(claims) == 1
    assert claims[0]["timestamp_s"] == 10.5
    assert "revenue" in claims[0]["claim_text"].lower()
