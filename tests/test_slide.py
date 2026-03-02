import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from core.slide_processor import SlideProcessor
import json

@patch('core.slide_processor.logger')
def test_slide_processor_mock_flow(mock_logger, tmp_path):
    # This tests the fallback logic out-of-the-box when api keys and pdf2image might not be present
    processor = SlideProcessor()
    processor.client = None # Ensure mock mode
    
    # Process a fake deck
    df = processor.process_deck("dummy_deck.pdf", slide_durations_s=[10.0, 15.0])
    
    # We expect the mock process_deck to just run pdf_to_images (which mocks 1 slide if it fails)
    # Then analyze that 1 slide
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert "timestamp_s" in df.columns
    assert "has_chart" in df.columns
    assert "extracted_text" in df.columns
    
    assert df.iloc[0]["has_chart"] == True
    assert "Revenue" in df.iloc[0]["extracted_text"]
    
    metrics = json.loads(df.iloc[0]["key_metrics_json"])
    assert metrics.get("Revenue") == "$1.5B"
