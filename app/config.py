"""
Configuration settings for TraderBlock MVP
"""
import os
from typing import Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Database
    database_url: str = "postgresql://hugocanseco@localhost:5432/traderblock_mvp1_db"
    
    # Security
    secret_key: str = "your-super-secret-key-change-this"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    
    # APIs (optional)
    reddit_client_id: Optional[str] = None
    reddit_client_secret: Optional[str] = None
    polygon_api_key: Optional[str] = None
    
    # Redis
    redis_url: str = "redis://localhost:6379"
    
    # Environment
    environment: str = "development"
    
    # AI/ML Settings
    prediction_confidence_threshold: float = 0.6
    sentiment_update_interval: int = 4  # hours
    max_predictions_per_user: int = 50
    
    # Stock Data
    default_symbols: list = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", 
        "META", "NVDA", "JPM", "JNJ", "V"
    ]
    
    # CORS
    allowed_origins: list = [
        "http://localhost:3000",
        "http://localhost:8080",
        "https://yourdomain.com"
    ]

    class Config:
        env_file = ".env"


# Create global settings instance
settings = Settings()

# Validation
def validate_settings():
    """Validate critical settings"""
    required_settings = [
        "database_url", 
        "secret_key",
        "redis_url"
    ]
    
    for setting in required_settings:
        value = getattr(settings, setting)
        if not value or value == "your-super-secret-key-change-this":
            raise ValueError(f"Missing or invalid setting: {setting}")
    
    return True


# Environment helpers
def is_development() -> bool:
    return settings.environment == "development"

def is_production() -> bool:
    return settings.environment == "production"