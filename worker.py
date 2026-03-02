import os
from celery import Celery
from datetime import datetime, timedelta

# Internal imports for the heavy lifting
from core.audio_processor import AudioProcessor
from core.video_processor import VideoProcessor
from core.transcript_processor import TranscriptProcessor
from core.slide_processor import SlideProcessor
from engine.fusion import MultimodalFusion
from engine.temporal_reasoning import TemporalReasoningEngine
from engine.fact_checker import CrossModalFactChecker
from engine.prediction import PredictionEngine
from engine.compliance import ComplianceChecker
from engine.anomaly_detector import AnomalyDetector
from services.stock_api import StockApiService
from services.alert_service import AlertService
from services.db_service import DatabaseService

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery("finaceai_worker", broker=REDIS_URL, backend=REDIS_URL)

@celery_app.task(bind=True)
def run_multimodal_analysis(self, video_path: str, slide_pdf_path: str, company_ticker: str, call_duration_s: float):
    """
    Celery task that mirrors the logic formerly in main.py _orchestrate_analysis.
    """
    job_id = self.request.id
    db = DatabaseService()
    
    def update_prog(msg, pct):
        self.update_state(state='PROGRESS', meta={'progress': f"{pct}% — {msg}"})
        db.update_job_progress(job_id, f"{pct}% — {msg}")

    try:
        frames_dir = f"/tmp/{job_id}_frames"
        audio_path = f"/tmp/{job_id}_audio.wav"

        update_prog("Extracting audio", 10)
        audio_proc = AudioProcessor()
        audio_proc.extract_audio(video_path, audio_path)

        update_prog("Transcribing speech", 25)
        transcript_proc = TranscriptProcessor()
        transcript_df = transcript_proc.transcribe(audio_path)

        update_prog("Analyzing vocal tone", 35)
        audio_df = audio_proc.analyze_tone_and_hesitation(audio_path)
        
        update_prog("Identifying speakers", 40)
        diarization_df = audio_proc.perform_diarization(audio_path)

        update_prog("Analyzing facial expressions", 50)
        video_proc = VideoProcessor(fps_extraction_rate=1.0)
        frame_paths = video_proc.extract_frames(video_path, frames_dir)
        video_df = video_proc.analyze_facial_expressions(frame_paths)

        slide_df = None
        if slide_pdf_path:
            update_prog("Analyzing slides", 60)
            slide_proc = SlideProcessor()
            slide_df = slide_proc.process_deck(slide_pdf_path)

        update_prog("Fusing multimodal streams", 75)
        fusion = MultimodalFusion(frequency="1s")
        fused_df = fusion.align_streams(
            duration_seconds=call_duration_s,
            audio_df=audio_df,
            video_df=video_df,
            text_df=transcript_df,
            slide_df=slide_df,
            diarization_df=diarization_df
        )

        update_prog("Running temporal reasoning", 85)
        temporal_engine = TemporalReasoningEngine(window_size_s=30)
        sentiment_df = temporal_engine.track_sentiment_curve(fused_df)
        temporal_insights = temporal_engine.extract_temporal_insights(sentiment_df)

        update_prog("Cross-modal fact checking", 90)
        fact_check_alerts = []
        if slide_df is not None and not transcript_df.empty:
            fact_checker = CrossModalFactChecker()
            claims = transcript_proc.extract_claims(transcript_df)
            for claim in claims:
                active_rows = slide_df[slide_df["timestamp_s"] <= claim["timestamp_s"]]
                if not active_rows.empty:
                    active_slide = active_rows.iloc[-1]
                    result = fact_checker.validate_claim(
                        claim["claim_text"],
                        active_slide["extracted_text"],
                        active_slide["key_metrics_json"],
                    )
                    result["claim"] = claim["claim_text"]
                    result["timestamp_s"] = claim["timestamp_s"]
                    fact_check_alerts.append(result)

        update_prog("Generating prediction", 95)
        predictor = PredictionEngine()
        prediction = predictor.predict_movement(
            ticker=company_ticker,
            sentiment_df=sentiment_df,
            temporal_insights=temporal_insights,
            fact_check_alerts=fact_check_alerts,
        )
        compliance_result = ComplianceChecker().check_compliance(prediction.__dict__)
        prediction.is_compliant = compliance_result["is_compliant"]

        update_prog("Fetching market performance", 98)
        stock_service = StockApiService()
        market_df = stock_service.get_price_history(
            ticker=company_ticker,
            start_time=datetime.now() - timedelta(hours=1),
            duration_minutes=int(call_duration_s / 60)
        )
        prediction.market_performance = {
            "start_price": market_df["price"].iloc[0],
            "end_price": market_df["price"].iloc[-1],
            "pct_change": ((market_df["price"].iloc[-1] / market_df["price"].iloc[0]) - 1) * 100
        }
        
        # Phase 4.2: Sector Context
        prediction.sector_benchmark = stock_service.get_sector_sentiment(company_ticker)

        # Phase 5.4: Real-time Alerts for Critical Findings
        alert_service = AlertService()
        for a in anomalies:
            if a.get("severity") == "HIGH":
                alert_service.notify_critical_finding(company_ticker, a)
        
        for fc in fact_check_alerts:
            if fc.get("entailment") == "contradicted":
                 alert_service.notify_critical_finding(company_ticker, fc)

        # Final return values for Celery result backend
        result_dict = {
            "ticker": prediction.ticker,
            "direction": prediction.direction,
            "confidence_score": prediction.confidence_score,
            "confidence_interval": prediction.confidence_interval,
            "key_drivers": prediction.key_drivers,
            "temporal_insight_count": len(temporal_insights),
            "fact_check_alert_count": len(fact_check_alerts),
            "is_compliant": prediction.is_compliant,
            "sentiment_data": sentiment_df.reset_index().rename(columns={"index": "time_td"}).to_dict(orient="records") if sentiment_df is not None else [],
            "fact_check_alerts": fact_check_alerts,
            "market_performance": prediction.market_performance,
            "sector_benchmark": prediction.sector_benchmark,
            "anomalies": anomalies
        }

        db.finalize_job(job_id, result_dict)
        return result_dict

    except Exception as exc:
        self.update_state(state='FAILURE', meta={'error': str(exc)})
        raise
