import os
import json
from datetime import datetime, timedelta
from typing import Optional
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from worker import run_multimodal_analysis, celery_app
from engine.compliance import ComplianceChecker
from services.stock_api import StockApiService
from services.rag_service import RAGService
from services.db_service import DatabaseService, init_db
from services.report_service import ReportService
from fastapi.responses import FileResponse

init_db()
rag_service = RAGService()
db_service = DatabaseService()
report_service = ReportService()

app = FastAPI(
    title="Multimodal Financial Analysis Engine",
    description="Analyzes earnings calls by fusing audio, video, slides, and transcripts.",
    version="1.0.0",
)

class AnalysisRequest(BaseModel):
    video_path: str
    slide_pdf_path: Optional[str] = None
    company_ticker: str
    call_duration_s: float = 3600.0

class AnalysisResponse(BaseModel):
    job_id: str
    status: str
    message: str

class ChatRequest(BaseModel):
    query: str

@app.post("/chat/{job_id}")
async def chat_with_call(job_id: str, request: ChatRequest):
    """Answers natural language queries about a specific analysis job."""
    task_result = celery_app.AsyncResult(job_id)
    if not task_result.ready():
        raise HTTPException(status_code=400, detail="Job not yet complete.")
    
    result_data = task_result.result
    # Add a simple cache or just pass the full result block to RAG
    answer = rag_service.query_call(request.query, result_data)
    return {"answer": answer}

@app.get("/jobs")
async def list_analysis_jobs(ticker: str = None):
    """Returns a list of all analysis jobs from the database."""
    jobs = db_service.list_jobs(ticker)
    return [
        {
            "job_id": j.job_id,
            "ticker": j.ticker,
            "status": j.status,
            "direction": j.direction,
            "confidence_score": j.confidence_score,
            "is_compliant": j.is_compliant,
            "created_at": j.created_at.isoformat()
        } for j in jobs
    ]

@app.get("/report/{job_id}")
async def get_report(job_id: str):
    """Generates and returns a PDF report for a job."""
    job = db_service.get_job(job_id)
    if not job or job.status != "done":
        raise HTTPException(status_code=400, detail="Job not found or not complete.")
    
    # Flatten job for report service
    data = {
        "ticker": job.ticker,
        "direction": job.direction,
        "confidence_score": job.confidence_score,
        "is_compliant": job.is_compliant,
        "key_drivers": job.key_drivers,
        "fact_check_alerts": job.fact_check_alerts
    }
    
    report_path = f"/tmp/{job_id}_report.pdf"
    report_service.generate_report(data, report_path)
    
    return FileResponse(report_path, filename=f"FinaceAI_Report_{job.ticker}_{job_id}.pdf")
async def start_analysis(request: AnalysisRequest):
    """Starts a Celery task for multimodal analysis."""
    ticker = request.company_ticker
    task = run_multimodal_analysis.delay(
        request.video_path, 
        request.slide_pdf_path, 
        ticker, 
        request.call_duration_s
    )
    # Persist the initial job skeleton to the DB
    db_service.create_job(task.id, ticker)
    
    return AnalysisResponse(
        job_id=task.id,
        status="queued",
        message=f"Analysis for {ticker} has been queued as task {task.id}."
    )

@app.get("/status/{job_id}")
async def get_status(job_id: str):
    """Polls the status of the job from the persistent database."""
    job = db_service.get_job(job_id)
    if not job:
        # Fallback to Celery if not found in our DB yet
        task_result = celery_app.AsyncResult(job_id)
        return {
            "job_id": job_id,
            "status": task_result.status.lower(),
            "progress": "0%",
            "result": None,
            "error": None
        }
    
    return {
        "job_id": job.job_id,
        "status": job.status,
        "progress": job.progress,
        "result": {
            "ticker": job.ticker,
            "direction": job.direction,
            "confidence_score": job.confidence_score,
            "confidence_interval": job.confidence_interval,
            "key_drivers": job.key_drivers,
            "is_compliant": job.is_compliant,
            "sentiment_data": job.sentiment_data,
            "fact_check_alerts": job.fact_check_alerts,
            "market_performance": job.market_performance,
            "sector_benchmark": job.sector_benchmark
        } if job.status == "done" else None,
        "error": None
    }

@app.get("/health")
def health():
    return {"status": "healthy", "engine": "Multimodal Financial Analysis Engine v2.0 (Celery-powered)"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
