import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class AudioProcessor:
    """
    Handles extraction of audio from video, and subsequent processing of the audio track
    for acoustic features (tone, hesitation, pitch, energy) using librosa.
    """
    def __init__(self):
        self.diarization_pipeline = None
        # In production, you'd load this with a HF token: 
        # self.diarization_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token="HF_TOKEN")
        
    def extract_audio(self, video_path: str, output_path: str) -> str:
        """
        Extracts audio track from a video file using moviepy.
        """
        logger.info(f"Extracting audio from {video_path} to {output_path}")
        try:
            from moviepy.editor import VideoFileClip
            video = VideoFileClip(video_path)
            audio = video.audio
            audio.write_audiofile(output_path, logger=None)
            video.close()
        except ImportError:
            logger.error("moviepy not installed. Install with: pip install moviepy")
            # Fallback for testing/stubbing
            with open(output_path, 'w') as f:
                f.write("mock audio content")
                
        return output_path
        
    def analyze_tone_and_hesitation(self, audio_path: str, hop_length: int = 512) -> pd.DataFrame:
        """
        Analyzes audio for tone and hesitation markers over time using Librosa.
        Hop length determines the temporal resolution.
        
        Returns:
            pd.DataFrame with ['timestamp_s', 'energy', 'pitch_mean', 'is_hesitation']
        """
        logger.info(f"Analyzing tone for {audio_path}")
        try:
            import librosa
            # Load audio
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            # 1. Energy (RMS) - Low energy might indicate silence/hesitation
            rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
            
            # 2. Pitch (Fundamental Frequency)
            f0, voiced_flag, voiced_probs = librosa.pyin(
                y, 
                sr=sr, 
                hop_length=hop_length, 
                fmin=librosa.note_to_hz('C2'), 
                fmax=librosa.note_to_hz('C7')
            )
            
            # Convert frame indices to time
            times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
            
            df = pd.DataFrame({
                "timestamp_s": times,
                "energy": rms,
                "pitch": f0, # Pitch in Hz, NaN if unvoiced
                "voiced_prob": voiced_probs
            })
            
            # Heuristic: High hesitation = very low energy or long unvoiced stretches in the middle of speech
            # Real implementation would use a trained classifier on these features + textual tokens
            df['is_hesitation'] = df['energy'] < (df['energy'].mean() * 0.1) 
            
            # Smooth out nan pitches
            df['pitch'] = df['pitch'].ffill().bfill()
            
            return df
            
        except ImportError:
            logger.error("librosa not installed. Returning mock data.")
            return pd.DataFrame({
                "timestamp_s": [0.0, 1.0, 2.0],
                "energy": [0.5, 0.05, 0.6],
                "pitch": [120.0, 120.0, 125.0],
                "voiced_prob": [0.9, 0.1, 0.8],
                "is_hesitation": [False, True, False]
            })

    def perform_diarization(self, audio_path: str) -> pd.DataFrame:
        """
        Identifies who is speaking and when.
        Returns a DataFrame with columns: [start_s, end_s, speaker_id]
        """
        logger.info(f"Performing speaker diarization on {audio_path}")
        
        # In production:
        # if self.diarization_pipeline:
        #     diarization = self.diarization_pipeline(audio_path)
        #     return pd.DataFrame([{"start_s": s.start, "end_s": s.end, "speaker_id": spk} for s, _, spk in diarization.itertracks(yield_label=True)])
            
        # Mocking multi-speaker output for demonstration (Phase 2B)
        # Assuming a 60s sample call
        data = [
            {"start_s": 0.0, "end_s": 40.0, "speaker_id": "SPEAKER_CEO"},
            {"start_s": 40.1, "end_s": 50.0, "speaker_id": "SPEAKER_ANALYST_1"},
            {"start_s": 50.1, "end_s": 120.0, "speaker_id": "SPEAKER_CEO"},
        ]
        return pd.DataFrame(data)
