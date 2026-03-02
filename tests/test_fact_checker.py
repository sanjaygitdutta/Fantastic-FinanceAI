import pytest
from unittest.mock import patch, MagicMock
from engine.fact_checker import CrossModalFactChecker

@patch('engine.fact_checker.logger')
def test_fact_checker_mock(mock_logger):
    # Tests the mock fallback in case API key is missing
    checker = CrossModalFactChecker()
    checker.client = None
    
    result = checker.validate_claim(
        claim="Our revenue reached 2 million.",
        slide_context_text="Q1 Performance summary",
        slide_metrics_json='{"Revenue": "$2.0M"}'
    )
    
    assert result["entailment"] == "supported"
    assert result["confidence"] > 0.8
    
    
    result_miss = checker.validate_claim(
        claim="We are planning to fire the CEO.",
        slide_context_text="Q1 Performance summary",
        slide_metrics_json='{"Revenue": "$2.0M"}'
    )
    
    assert result_miss["entailment"] == "not_mentioned"
