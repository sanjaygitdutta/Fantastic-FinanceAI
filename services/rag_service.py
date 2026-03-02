import logging
from typing import List, Dict
from google import genai
from google.genai import types
from config import settings

logger = logging.getLogger(__name__)

class RAGService:
    """
    Service to provide natural language Q&A over the multimodal analysis results.
    """
    def __init__(self):
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.model_id = "gemini-2.5-flash"

    def query_call(self, query: str, context_data: Dict) -> str:
        """
        Answers a user query based on the analysis context.
        context_data should include ticker, transcript, sentiment_data, fact_check_alerts, etc.
        """
        logger.info(f"Querying RAG for: {query}")
        
        # Prepare context summary
        ticker = context_data.get("ticker", "Unknown")
        # Truncate transcript if too long for simple prompt injections, or use retrieval
        # For this implementation, we'll build a rich context prompt
        
        prompt = f"""
        You are a senior financial analyst assistant. You are helping a user understand an earnings call for {ticker}.
        
        ANALYSIS CONTEXT:
        - Ticker: {ticker}
        - Prediction: {context_data.get('direction')} (Confidence: {context_data.get('confidence_score')})
        - Fact Check Alerts: {json.dumps(context_data.get('fact_check_alerts', []), indent=2)}
        - Key Drivers: {context_data.get('key_drivers', [])}
        
        TRANSCRIPT EXCERPT:
        {self._format_transcript(context_data.get('sentiment_data', []))}
        
        USER QUERY:
        {query}
        
        INSTRUCTIONS:
        Answer the query accurately based ONLY on the provided context. If the information is missing, say you don't know. 
        Keep your response professional and data-driven.
        """
        
        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2)
            )
            return response.text
        except Exception as e:
            logger.error(f"RAG Error: {e}")
            return f"I encountered an error while processing your request: {str(e)}"

    def _format_transcript(self, sentiment_data: List[Dict]) -> str:
        """Helper to format the transcript/sentiment timeline for the prompt."""
        # Just taking a subset or summarizing for the prototype
        if not sentiment_data:
            return "No transcript data available."
            
        summary = ""
        for i, entry in enumerate(sentiment_data[::60]): # Sample every minute to avoid token limits in simple RAG
            summary += f"Minute {i}: Sentiment={entry.get('composite_sentiment')}, Speaker={entry.get('diarization_speaker_id', 'Unknown')}\n"
        return summary
