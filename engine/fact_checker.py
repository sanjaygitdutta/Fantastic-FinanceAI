import logging
import json
from google import genai
from config import settings

logger = logging.getLogger(__name__)

class CrossModalFactChecker:
    """
    Validates statements made in the transcript stream against data parsed
    from the slide stream at the overlapping timestamp.
    """
    def __init__(self):
        self.api_key = settings.gemini_api_key
        if self.api_key:
            self.client = genai.Client(api_key=self.api_key)
        else:
            self.client = None
            logger.warning("GEMINI_API_KEY not found. Fact checking will run in mock mode.")
        
    def validate_claim(self, claim: str, slide_context_text: str, slide_metrics_json: str) -> dict:
        """
        Checks if the spoken claim is supported, contradicted, or not mentioned 
        in the currently displayed slide context.
        """
        logger.info(f"Validating claim: '{claim}'")
        
        if not self.client:
            # Fallback for testing without API keys
            if "revenue" in claim.lower() and "revenue" in slide_metrics_json.lower():
                return {
                    "entailment": "supported", 
                    "confidence": 0.85, 
                    "reasoning": "Mock: Claim mentions revenue which is present in slide metrics."
                }
            return {
                "entailment": "not_mentioned", 
                "confidence": 0.5, 
                "reasoning": "Mock: Could not find supporting data."
            }

        prompt = f"""
        You are a strict financial auditor. 
        Compare the SPOKEN CLAIM made by an executive with the SLIDE CONTEXT displayed at that exact moment.
        
        SPOKEN CLAIM: "{claim}"
        
        SLIDE TEXT SUMMARY: "{slide_context_text}"
        SLIDE METRICS: {slide_metrics_json}
        
        Task:
        Determine if the slide data supports, contradicts, or does not mention the claim.
        
        Respond ONLY with a JSON object in exactly this format:
        {{
            "entailment": "supported" | "contradicted" | "not_mentioned",
            "confidence": <float between 0.0 and 1.0>,
            "reasoning": "<brief explanation of why>"
        }}
        """
        
        try:
            # Using gemini-2.5-flash for fast reasoning logic
            response = self.client.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0 # Deterministic for factual evaluation
                )
            )
            
            return json.loads(response.text)
            
        except Exception as e:
            logger.error(f"Fact checking API failure: {e}")
            return {
                "entailment": "error",
                "confidence": 0.0,
                "reasoning": f"API Error: {str(e)}"
            }
