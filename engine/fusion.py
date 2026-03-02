import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class MultimodalFusion:
    """
    Combines outputs from separate stream processors (Audio, Video, Text, Image)
    into a single temporally-aligned overarching dataframe using pandas.
    """
    def __init__(self, frequency: str = "1s"):
        """
        Args:
            frequency: The frequency for the unified timeline (e.g., '1s' for 1 second)
        """
        self.frequency = frequency
        
    def align_streams(
        self, 
        duration_seconds: float,
        audio_df: pd.DataFrame = None, 
        video_df: pd.DataFrame = None, 
        text_df: pd.DataFrame = None, 
        slide_df: pd.DataFrame = None,
        diarization_df: pd.DataFrame = None
    ) -> pd.DataFrame:
        """
        Takes disparate data points with independent timelines and interpolates
        or aggregates them into a unified temporal heartbeat.
        
        Returns: A pandas DataFrame indexed by time including speaker_id if available.
        """
        logger.info(f"Aligning multimodal streams at frequency {self.frequency}")
        
        # Create a master timeline
        master_index = pd.timedelta_range(start="0s", end=f"{duration_seconds}s", freq=self.frequency)
        master_df = pd.DataFrame(index=master_index)
        
        # Helper to prepare individual dataframes
        def prepare_df(df: pd.DataFrame, prefix: str):
            if df is None or df.empty:
                return pd.DataFrame()
            
            # Ensure it has the right index
            if 'timestamp_s' in df.columns:
                df = df.copy()
                df['timestamp_td'] = pd.to_timedelta(df['timestamp_s'], unit='s')
                df = df.set_index('timestamp_td')
                df = df.drop(columns=['timestamp_s'])
            elif 'start_s' in df.columns:
                # Special case for diarization overlapping segments
                df = df.copy()
                df['timestamp_td'] = pd.to_timedelta(df['start_s'], unit='s')
                df = df.set_index('timestamp_td')
            elif not isinstance(df.index, pd.TimedeltaIndex):
                logger.warning(f"DataFrame {prefix} does not have 'timestamp_s', 'start_s' or TimedeltaIndex. Skipping.")
                return pd.DataFrame()
                
            # Rename columns to avoid collisions
            df = df.add_prefix(f"{prefix}_")
            return df.sort_index()

        audio_prepared = prepare_df(audio_df, "audio")
        video_prepared = prepare_df(video_df, "video")
        text_prepared = prepare_df(text_df, "text")
        slide_prepared = prepare_df(slide_df, "slide")
        diarization_prepared = prepare_df(diarization_df, "diarization")
        
        result_df = master_df
        
        streams = [
            ("audio", audio_prepared), 
            ("video", video_prepared), 
            ("text", text_prepared), 
            ("slide", slide_prepared),
            ("diarization", diarization_prepared)
        ]
        
        for name, sdf in streams:
            if not sdf.empty:
                result_df = pd.merge_asof(
                    result_df, 
                    sdf, 
                    left_index=True, 
                    right_index=True, 
                    direction="backward",
                    tolerance=pd.Timedelta("10s") if name == "diarization" else pd.Timedelta("5s")
                )
                
        # Forward fill diarization and slide data (as they persist across intervals)
        fill_prefixes = ['slide_', 'diarization_']
        for prefix in fill_prefixes:
            cols = [c for c in result_df.columns if c.startswith(prefix)]
            if cols:
                result_df[cols] = result_df[cols].ffill()
                
        return result_df
