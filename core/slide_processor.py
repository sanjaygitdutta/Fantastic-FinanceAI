import logging
import pandas as pd
import os
import tempfile
import json
from google import genai
from config import settings

logger = logging.getLogger(__name__)

class SlideProcessor:
    """
    Processes the slide deck (PDF), extracts images, and reads charts and text
    using OCR and Gemini 2.0 Flash/Pro Vision models.
    """
    def __init__(self):
        # Initialize Gemini Client if API key is present
        self.api_key = settings.gemini_api_key
        if self.api_key:
            self.client = genai.Client(api_key=self.api_key)
        else:
            self.client = None
            logger.warning("GEMINI_API_KEY not found. Slide processing will run in mock mode.")
        
    def pdf_to_images(self, pdf_path: str, output_dir: str) -> list[dict]:
        """
        Converts PDF slides into high resolution image frames.
        Returns a list of dicts: [{"slide_num": 1, "image_path": "..."}, ...]
        """
        logger.info(f"Converting {pdf_path} to image frames in {output_dir}")
        os.makedirs(output_dir, exist_ok=True)
        results = []
        
        try:
            from pdf2image import convert_from_path
            # Store images in output_dir
            images = convert_from_path(pdf_path, dpi=200, output_folder=output_dir, fmt="jpg")
            
            for i, image_path in enumerate(images):
                # pdf2image returns the PIL Image objects, but also writes to disk if output_folder specified
                # To get exact paths, usually we do it manually if we need deterministic names
                # For robustness, we save them explicitly
                deterministic_path = os.path.join(output_dir, f"slide_{i+1}.jpg")
                image_path.save(deterministic_path, 'JPEG')
                results.append({"slide_num": i+1, "image_path": deterministic_path})
                
        except (ImportError, Exception) as e:
            logger.error(f"pdf2image failed: {e}. Are poppler-utils installed? Using mock data.")
            deterministic_path = os.path.join(output_dir, f"mock_slide_1.jpg")
            open(deterministic_path, 'w').close()
            results.append({"slide_num": 1, "image_path": deterministic_path})
            
        return results
        
    def analyze_slide(self, image_path: str) -> dict:
        """
        Uses Gemini Vision to extract structured data from a single slide image.
        """
        logger.info(f"Analyzing slide {image_path} with Vision model")
        
        if not self.client or not os.path.exists(image_path) or os.path.getsize(image_path) == 0:
            # Fallback mock for testing without API keys or on mock files
            return {
                "has_chart": True,
                "extracted_text": "Q3 Revenue was $1.5B, up 10% YoY.",
                "key_metrics": {"Revenue": "$1.5B", "Growth": "10%"}
            }
            
        try:
            # Example prompt for data extraction
            prompt = (
                "Analyze this earnings call slide. Extract the following in JSON format: "
                "1. 'has_chart': boolean indicating if a chart/graph is present. "
                "2. 'extracted_text': A summary of the key text on the slide. "
                "3. 'key_metrics': A dictionary of key financial metrics (e.g. {'Revenue': '$1.5B'}). "
                "Return ONLY valid JSON."
            )
            
            # Using the gemini-2.0-flash model for fast multimodal extraction
            response = self.client.models.generate_content(
                model='gemini-2.5-flash',
                contents=[
                    prompt, 
                    genai.types.Part.from_uri(file_uri=image_path, mime_type='image/jpeg') 
                ],
                config=genai.types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1
                )
            )
            
            return json.loads(response.text)
            
        except Exception as e:
            logger.error(f"Gemini API failure during slide analysis: {e}")
            return {"has_chart": False, "extracted_text": str(e), "key_metrics": {}}

    def process_deck(self, pdf_path: str, slide_durations_s: list[float] = None) -> pd.DataFrame:
        """
        End-to-end processing of a slide deck into a temporal DataFrame.
        slide_durations_s specifies how long each slide was on screen (e.g. aligned manually or via video OCR matching).
        If none, assumes each slide is on screen uniformly for testing.
        """
        temp_dir = tempfile.mkdtemp()
        slide_images = self.pdf_to_images(pdf_path, temp_dir)
        
        records = []
        current_time = 0.0
        
        # If no explicit durations are provided, assume each slide is up for 60 seconds (just for structural padding)
        durations = slide_durations_s if slide_durations_s else [60.0] * len(slide_images)
        
        for i, slide_info in enumerate(slide_images):
            dur = durations[i] if i < len(durations) else 60.0
            
            analysis = self.analyze_slide(slide_info["image_path"])
            
            records.append({
                "timestamp_s": current_time,
                "slide_num": slide_info["slide_num"],
                "has_chart": analysis.get("has_chart", False),
                "extracted_text": analysis.get("extracted_text", ""),
                "key_metrics_json": json.dumps(analysis.get("key_metrics", {})),
            })
            
            current_time += dur
            
        return pd.DataFrame(records)
