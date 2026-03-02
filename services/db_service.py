import os
from sqlalchemy import create_engine, Column, String, Float, JSON, Boolean, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://admin:password@localhost:5432/finaceai")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class AnalysisJob(Base):
    __tablename__ = "analysis_jobs"

    job_id = Column(String, primary_key=True, index=True)
    ticker = Column(String, index=True)
    status = Column(String, default="queued")
    progress = Column(String, default="0%")
    
    # Prediction Results
    direction = Column(String)
    confidence_score = Column(Float)
    confidence_interval = Column(JSON)
    key_drivers = Column(JSON)
    is_compliant = Column(Boolean)
    
    # Multimodal Data
    sentiment_data = Column(JSON)
    fact_check_alerts = Column(JSON)
    market_performance = Column(JSON)
    sector_benchmark = Column(Float)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

def init_db():
    Base.metadata.create_all(bind=engine)

class DatabaseService:
    def __init__(self):
        self.session = SessionLocal()

    def create_job(self, job_id: str, ticker: str):
        job = AnalysisJob(job_id=job_id, ticker=ticker)
        self.session.add(job)
        self.session.commit()
        return job

    def update_job_progress(self, job_id: str, progress: str, status: str = "running"):
        job = self.session.query(AnalysisJob).filter(AnalysisJob.job_id == job_id).first()
        if job:
            job.progress = progress
            job.status = status
            self.session.commit()

    def finalize_job(self, job_id: str, results: dict):
        job = self.session.query(AnalysisJob).filter(AnalysisJob.job_id == job_id).first()
        if job:
            job.status = "done"
            job.progress = "100%"
            job.direction = results.get("direction")
            job.confidence_score = results.get("confidence_score")
            job.confidence_interval = results.get("confidence_interval")
            job.key_drivers = results.get("key_drivers")
            job.is_compliant = results.get("is_compliant")
            job.sentiment_data = results.get("sentiment_data")
            job.fact_check_alerts = results.get("fact_check_alerts")
            job.market_performance = results.get("market_performance")
            job.sector_benchmark = results.get("sector_benchmark")
            self.session.commit()

    def get_job(self, job_id: str):
        return self.session.query(AnalysisJob).filter(AnalysisJob.job_id == job_id).first()

    def list_jobs(self, ticker: str = None):
        """Returns all jobs, optionally filtered by ticker."""
        query = self.session.query(AnalysisJob)
        if ticker:
            query = query.filter(AnalysisJob.ticker == ticker)
        return query.order_by(AnalysisJob.created_at.desc()).all()
