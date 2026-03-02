import logging
import pandas as pd
import os

logger = logging.getLogger(__name__)

class VideoProcessor:
    """
    Analyzes video frames for visual cues such as facial expressions, eye movement,
    or posture that indicate confidence, hesitation, or negative sentiment.
    """
    def __init__(self, fps_extraction_rate: float = 1.0):
        self.fps_extraction_rate = fps_extraction_rate
        
    def extract_frames(self, video_path: str, output_dir: str) -> list[str]:
        """
        Extracts frames from video at a specified framerate using OpenCV.
        Returns a list of extracted frame paths.
        """
        logger.info(f"Extracting frames from {video_path} at {self.fps_extraction_rate} fps to {output_dir}")
        os.makedirs(output_dir, exist_ok=True)
        frame_paths = []
        
        try:
            import cv2
            vidcap = cv2.VideoCapture(video_path)
            fps = vidcap.get(cv2.CAP_PROP_FPS)
            
            # If we want 1 frame per second, we grab every Nth frame
            frame_interval = int(fps / self.fps_extraction_rate)
            
            success, image = vidcap.read()
            count = 0
            while success:
                if count % frame_interval == 0:
                    timestamp_s = count / fps
                    frame_name = f"frame_{timestamp_s:.2f}.jpg"
                    frame_path = os.path.join(output_dir, frame_name)
                    cv2.imwrite(frame_path, image)
                    frame_paths.append(frame_path)
                    
                success, image = vidcap.read()
                count += 1
            vidcap.release()
            
        except ImportError:
            logger.error("opencv-python not installed. Skipping frame extraction.")
            # Mock behavior
            frame_paths = [os.path.join(output_dir, "mock_frame_0.00.jpg")]
            for fp in frame_paths:
                open(fp, 'w').close()
                
        return frame_paths
        
    def analyze_facial_expressions(self, frame_paths: list[str]) -> pd.DataFrame:
        """
        Runs expression analysis model (e.g. DeepFace) on extracted frames.
        Returns a time-series DataFrame of emotions.
        """
        logger.info(f"Analyzing facial expressions from {len(frame_paths)} frames")
        records = []
        
        try:
            from deepface import DeepFace
            
            for path in frame_paths:
                # Extract timestamp from filename (format: frame_1.23.jpg)
                filename = os.path.basename(path)
                timestamp_s = float(filename.replace("frame_", "").replace(".jpg", ""))
                
                try:
                    # Enforce extract_faces=False if we just want emotion, but standard usage:
                    analysis = DeepFace.analyze(path, actions=['emotion'], enforce_detection=False)
                    # DeepFace can return a list if multiple faces are found
                    if isinstance(analysis, list):
                        analysis = analysis[0]
                        
                    dominant_emotion = analysis.get('dominant_emotion', 'neutral')
                    emotions = analysis.get('emotion', {})
                    
                    records.append({
                        "timestamp_s": timestamp_s,
                        "dominant_emotion": dominant_emotion,
                        "emotion_angry_score": emotions.get('angry', 0.0),
                        "emotion_fear_score": emotions.get('fear', 0.0),
                        "emotion_happy_score": emotions.get('happy', 0.0),
                        "emotion_sad_score": emotions.get('sad', 0.0),
                        "emotion_surprise_score": emotions.get('surprise', 0.0),
                        "emotion_neutral_score": emotions.get('neutral', 0.0),
                    })
                except Exception as e:
                    logger.warning(f"Error analyzing frame {path}: {e}")
                    records.append({
                        "timestamp_s": timestamp_s,
                        "dominant_emotion": "error"
                    })
        except ImportError:
            logger.error("deepface not installed. Returning mock facial data.")
            for path in frame_paths:
                filename = os.path.basename(path)
                try:
                    timestamp_s = float(filename.replace("frame_", "").replace(".jpg", ""))
                except ValueError:
                    timestamp_s = 0.0
                    
                records.append({
                        "timestamp_s": timestamp_s,
                        "dominant_emotion": "neutral",
                        "emotion_angry_score": 0.0,
                        "emotion_neutral_score": 0.99,
                })
                
        return pd.DataFrame(records)
