import requests
import logging
import os

logger = logging.getLogger(__name__)

class AlertService:
    """
    Sends real-time alerts to external services (Slack/Discord/Teams) via webhooks.
    """
    def __init__(self, webhook_url: str = None):
        self.webhook_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL")

    def send_flash_alert(self, ticker: str, alert_type: str, message: str, severity: str = "INFO"):
        if not self.webhook_url:
            logger.warning("ALERT_DROPPED: No webhook_url configured.")
            return

        payload = {
            "text": f"🚨 *FINACE_AI FLASH ALERT* 🚨\n\n"
                    f"*Ticker:* {ticker}\n"
                    f"*Type:* {alert_type}\n"
                    f"*Severity:* {severity}\n"
                    f"*Finding:* {message}\n"
                    f"---\n"
                    f"Check the terminal for full diagnostics: http://localhost:8501"
        }

        try:
            response = requests.post(self.webhook_url, json=payload, timeout=5)
            if response.status_code >= 400:
                logger.error(f"WEBHOOK_ERR: {response.status_code} - {response.text}")
        except Exception as e:
            logger.error(f"WEBHOOK_EXCEPTION: {e}")

    def notify_critical_finding(self, ticker: str, finding_data: dict):
        """
        Specialized notification for high-severity findings (Contradictions, Dissonance).
        """
        alert_msg = finding_data.get("reason", finding_data.get("claim", "No details provided."))
        self.send_flash_alert(
            ticker=ticker,
            alert_type="CRITICAL_GUIDANCE_DIVERGENCE",
            message=alert_msg,
            severity="CRITICAL"
        )
