import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class TemporalReasoningEngine:
    """
    Analyzes the aligned multimodal dataframe across time to identify patterns,
    trends, and sentiment divergences (e.g., negative audio tone with positive text).
    """
    def __init__(self, window_size_s: int = 15):
        """
        Args:
            window_size_s: The rolling window size in seconds for smoothing/aggregating sentiment.
        """
        self.window_size_s = window_size_s
        
    def track_sentiment_curve(self, fused_data: pd.DataFrame) -> pd.DataFrame:
        """
        Generates continuous sentiment/confidence curves over the duration of the call.
        Assumes fused_data is indexed by pd.TimedeltaIndex.
        """
        logger.info(f"Tracking sentiment curve across temporal data (window={self.window_size_s}s)")
        
        if fused_data.empty:
            return pd.DataFrame()
            
        df = fused_data.copy()
        
        # 1. Text Sentiment (Mock base logic - would integrate VADER or LLM sentiment here natively)
        # Assuming we just do a basic keyword match on the merged text column if a real model isn't used
        if 'text_text' in df.columns:
            # Simple heuristic mapping for demonstration; normally this is an NLP model score [-1.0 to 1.0]
            def heuristic_text_sentiment(text):
                if not isinstance(text, str): return 0.0
                t = text.lower()
                positive = ['growth', 'revenue', 'exceeded', 'strong', 'record', 'confident']
                negative = ['missed', 'decline', 'headwinds', 'challenging', 'uncertainty']
                score = sum(1 for p in positive if p in t) - sum(1 for n in negative if n in t)
                # Normalize roughly to [-1, 1]
                return max(min(score * 0.5, 1.0), -1.0)
                
            df['text_sentiment_raw'] = df['text_text'].apply(heuristic_text_sentiment)
        else:
            df['text_sentiment_raw'] = 0.0
            
        # 2. Audio Tension/Hesitation (Inverse to sentiment)
        if 'audio_is_hesitation' in df.columns:
            # Hesitation -> negative sentiment modifier
            df['audio_tension_raw'] = df['audio_is_hesitation'].astype(float) * -0.5
        else:
            df['audio_tension_raw'] = 0.0
            
        # 3. Video Emotion (Map DeepFace outputs to a sentiment scale [-1.0 to 1.0])
        if 'video_dominant_emotion' in df.columns:
            emotion_mapping = {
                'happy': 0.8, 'surprise': 0.2, 'neutral': 0.0, 
                'sad': -0.5, 'fear': -0.8, 'angry': -0.9, 'error': 0.0
            }
            df['video_sentiment_raw'] = df['video_dominant_emotion'].map(emotion_mapping).fillna(0.0)
        else:
            df['video_sentiment_raw'] = 0.0

        # Calculate Rolling Averages to smooth the curve over time
        # The index is Timedelta, so rolling('15s') works perfectly natively in pandas
        rolling_window = f"{self.window_size_s}s"
        
        df['text_sentiment_smooth'] = df['text_sentiment_raw'].rolling(rolling_window, min_periods=1).mean()
        df['audio_tension_smooth'] = df['audio_tension_raw'].rolling(rolling_window, min_periods=1).mean()
        df['video_sentiment_smooth'] = df['video_sentiment_raw'].rolling(rolling_window, min_periods=1).mean()
        
        # 4. Composite Multimodal Sentiment
        # Weighted average of the three modalities
        weights = {'text': 0.5, 'audio': 0.25, 'video': 0.25}
        
        df['composite_sentiment'] = (
            (df['text_sentiment_smooth'] * weights['text']) + 
            (df['audio_tension_smooth'] * weights['audio']) + 
            (df['video_sentiment_smooth'] * weights['video'])
        )
        
        return df

    def extract_temporal_insights(self, sentiment_df: pd.DataFrame) -> list[dict]:
        """
        Identifies key moments (e.g., divergences between what is said and how it is said).
        Returns a list of insight dictionaries.
        """
        logger.info("Extracting insights from temporal patterns")
        insights = []
        
        if sentiment_df.empty:
            return insights
            
        # Example Anomaly 1: Divergence (Saying positive things, but looking/sounding negative)
        # text_sentiment is high (> 0.3) but video OR audio sentiment is low (< -0.3)
        if all(c in sentiment_df.columns for c in ['text_sentiment_smooth', 'video_sentiment_smooth', 'audio_tension_smooth']):
            
            divergence_mask = (sentiment_df['text_sentiment_smooth'] > 0.3) & \
                              ((sentiment_df['video_sentiment_smooth'] < -0.3) | (sentiment_df['audio_tension_smooth'] < -0.3))
                              
            # Find contiguous blocks of divergence (simplified logic)
            divergent_times = sentiment_df[divergence_mask].index
            
            # Group into discrete events if they are close together
            current_event_start = None
            last_time = None
            
            for t in divergent_times:
                if current_event_start is None:
                    current_event_start = t
                    last_time = t
                elif (t - last_time).total_seconds() > self.window_size_s:
                    # Gap found, close previous event
                    insights.append({
                        "type": "Modality Divergence",
                        "start_timestamp_s": current_event_start.total_seconds(),
                        "end_timestamp_s": last_time.total_seconds(),
                        "description": "Positive text content contradicted by negative facial/vocal cues."
                    })
                    current_event_start = t
                last_time = t
                
            if current_event_start is not None:
                insights.append({
                    "type": "Modality Divergence",
                    "start_timestamp_s": current_event_start.total_seconds(),
                    "end_timestamp_s": last_time.total_seconds(),
                    "description": "Positive text content contradicted by negative facial/vocal cues."
                })
                
        return insights
