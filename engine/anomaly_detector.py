import pandas as pd
import numpy as np
from typing import List, Dict

class AnomalyDetector:
    """
    Identifies 'Modal Dissonance' - discrepancies between text, video, and audio signals.
    """
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def detect_dissonance(self, fused_df: pd.DataFrame) -> List[Dict]:
        """
        Analyzes the fused timeline for points where signals diverge significantly.
        Example: Positive text sentiment but high vocal tension or negative facial expression.
        """
        anomalies = []
        
        if fused_df.empty:
            return anomalies

        # 1. Negative divergence (Fake Positivity)
        # Conditions: Text > 0.3 AND (Audio Tension > 0.6 OR Video < -0.3)
        fake_pos = fused_df[
            (fused_df['text_sentiment_smooth'] > 0.3) & 
            ((fused_df['audio_tension_smooth'] > 0.6) | (fused_df['video_sentiment_smooth'] < -0.3))
        ]
        
        for idx, row in fake_pos.iterrows():
            anomalies.append({
                "timestamp_s": int(idx),
                "type": "MODAL_DISSONANCE_NEGATIVE",
                "severity": "HIGH",
                "reason": "Positive verbal guidance contradicted by vocal tension/facial cues.",
                "signals": {
                    "text": round(row['text_sentiment_smooth'], 2),
                    "audio": round(row['audio_tension_smooth'], 2),
                    "video": round(row['video_sentiment_smooth'], 2)
                }
            })

        # 2. Positive divergence (Guidance Hedging / Hidden Optimism)
        # Conditions: Text < 0.0 AND (Audio Tension < 0.3 AND Video > 0.3)
        hidden_opt = fused_df[
            (fused_df['text_sentiment_smooth'] < -0.2) & 
            (fused_df['audio_tension_smooth'] < 0.3) & 
            (fused_df['video_sentiment_smooth'] > 0.3)
        ]
        
        for idx, row in hidden_opt.iterrows():
            anomalies.append({
                "timestamp_s": int(idx),
                "type": "HIDDEN_OPTIMISM",
                "severity": "MEDIUM",
                "reason": "Negative verbal guidance with calm/confident non-verbal cues.",
                "signals": {
                    "text": round(row['text_sentiment_smooth'], 2),
                    "audio": round(row['audio_tension_smooth'], 2),
                    "video": round(row['video_sentiment_smooth'], 2)
                }
            })

        # Filter for unique clusters (don't alert every second of a 5s block)
        return self._cluster_anomalies(anomalies)

    def _cluster_anomalies(self, anomalies: List[Dict], window: int = 10) -> List[Dict]:
        if not anomalies:
            return []
        
        clustered = []
        last_ts = -window
        
        for a in sorted(anomalies, key=lambda x: x['timestamp_s']):
            if a['timestamp_s'] > last_ts + window:
                clustered.append(a)
                last_ts = a['timestamp_s']
        
        return clustered
