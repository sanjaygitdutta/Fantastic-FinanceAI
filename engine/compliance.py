import logging
import re

logger = logging.getLogger(__name__)

class ComplianceChecker:
    """
    Checks the predictions and reasoning against SEC disclosure rules to ensure
    the system isn't generating non-compliant financial advice or failing to 
    flag material forward-looking statements appropriately.
    """
    def __init__(self):
        # SEC Safe Harbor keywords for forward-looking statements
        self.safe_harbor_keywords = [
            "believe", "expect", "anticipate", "estimate", "project", 
            "plan", "target", "forecast", "outlook", "guidance", "intend"
        ]
        
    def check_compliance(self, prediction_output: dict) -> dict:
        """
        Validates that the output doesn't violate regulatory logic.
        Specifically checks if 'bullish/bearish' predictions are derived from
        forward-looking statements without proper caveats.
        """
        logger.info("Running regulatory compliance checks on prediction output")
        
        flags = []
        is_compliant = True
        
        # 1. Check for 'Price Target' or 'Specific Stock Price' predictions 
        # (AI engines shouldn't predict exact prices to avoid 'Advice' regulations in some jurisdictions)
        drivers_text = " ".join(prediction_output.get("key_drivers", [])).lower()
        if re.search(r"\$\d+", drivers_text):
            flags.append("WARNING: Output contains specific dollar figures which may be interpreted as price targets.")
            
        # 2. Check if the prediction is heavily biased by forward-looking statements
        # If mean sentiment is high but mostly based on 'projected' growth.
        forward_looking_count = sum(1 for kw in self.safe_harbor_keywords if kw in drivers_text)
        if forward_looking_count > 3:
            flags.append("ADVISORY: Prediction is heavily reliant on forward-looking statements. Ensure SEC Safe Harbor disclaimer is attached.")

        # 3. Confidence Threshold Check
        # If the model is too confident (e.g. >95%) it might be flagged as misleading/reckless.
        if prediction_output.get("confidence_score", 0) > 0.95:
            is_compliant = False
            flags.append("NON-COMPLIANT: Confidence score exceeds safety threshold (0.95). Predictions must maintain uncertainty quantification.")

        return {
            "is_compliant": is_compliant,
            "flags": flags,
            "message": "Compliant" if is_compliant else "Regulatory Review Required",
            "required_disclaimer": (
                "This analysis is powered by AI and includes interpretations of forward-looking statements. "
                "Past performance is not indicative of future results. Not financial advice."
            )
        }
