import pytest
import pandas as pd
from unittest.mock import patch
from core.video_processor import VideoProcessor

@patch('core.video_processor.logger')
def test_video_processor_extract_mock(mock_logger, tmp_path):
    processor = VideoProcessor(fps_extraction_rate=1.0)
    out_dir = tmp_path / "frames"
    
    # Run extraction on a fake video - will fallback to mock
    frame_paths = processor.extract_frames("fake.mp4", str(out_dir))
    
    assert len(frame_paths) == 1
    assert "mock_frame_0.00.jpg" in frame_paths[0]
    
def test_video_processor_analyze_mock():
    # Tests the fallback behavior if deepface isn't strictly installed during unit testing
    processor = VideoProcessor()
    
    # Pass a list of mock frame paths (the timestamp is encoded in the filename)
    mock_paths = ["/path/to/frame_0.0.jpg", "/path/to/frame_1.5.jpg"]
    df = processor.analyze_facial_expressions(mock_paths)
    
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert "timestamp_s" in df.columns
    assert "dominant_emotion" in df.columns
    assert df.iloc[1]["timestamp_s"] == 1.5
