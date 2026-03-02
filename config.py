import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    app_name: str = "Multimodal Financial Analysis Engine"
    
    # AI & ML Engines
    gemini_api_key: str = ""
    openai_api_key: str = ""
    huggingface_token: str = "" # Required for pyannote.audio models
    
    # Financial Data
    polygon_api_key: str = ""
    
    # Infrastructure
    database_url: str = "postgresql://admin:password@db:5432/finaceai"
    redis_url: str = "redis://redis:6379/0"
    
    # Notifications
    alert_webhook_url: str = "" # Slack/Discord webhook for flash alerts
    
    log_level: str = "INFO"

    class Config:
        env_file = ".env"

settings = Settings()
