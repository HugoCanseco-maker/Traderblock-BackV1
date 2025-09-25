"""
TraderBlock MVP - Main FastAPI Application
"""
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
import logging
import time
from contextlib import asynccontextmanager

# Import configuration and database
from .config import settings, validate_settings, is_development
from .database import init_db, check_db_connection

# Import API routers
from .api import auth, predictions

# Configure logging
logging.basicConfig(
    level=logging.INFO if is_development() else logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    # Startup
    logger.info("Starting TraderBlock MVP...")
    
    try:
        # Validate settings
        validate_settings()
        logger.info("Configuration validated")
        
        # Check database connection
        if not check_db_connection():
            raise Exception("Database connection failed")
        
        # Initialize database
        init_db()
        logger.info("Database initialized")
        
        logger.info("TraderBlock MVP started successfully")
        
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down TraderBlock MVP...")


# Create FastAPI application
app = FastAPI(
    title="TraderBlock MVP API",
    description="AI-powered trading co-pilot built for Latino retail investors",
    version="1.0.0",
    docs_url="/docs" if is_development() else None,
    redoc_url="/redoc" if is_development() else None,
    lifespan=lifespan
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

# Add trusted host middleware for production
if not is_development():
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["yourdomain.com", "*.yourdomain.com"]
    )


# Add request timing middleware
@app.middleware("http")
async def add_process_time_header(request, call_next):
    """Add request timing to response headers"""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response


# Include API routers
app.include_router(auth.router, prefix="/api")
app.include_router(predictions.router, prefix="/api")


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "TraderBlock MVP API",
        "version": "1.0.0",
        "description": "AI-powered trading co-pilot for Latino retail investors",
        "docs": "/docs" if is_development() else "Contact admin for documentation",
        "status": "healthy"
    }


# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check database connection
        db_healthy = check_db_connection()
        
        return {
            "status": "healthy" if db_healthy else "unhealthy",
            "timestamp": time.time(),
            "database": "connected" if db_healthy else "disconnected",
            "version": "1.0.0"
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unhealthy", "error": str(e)}
        )


# API Info endpoint
@app.get("/api/info")
async def api_info():
    """API information and available endpoints"""
    return {
        "name": "TraderBlock MVP API",
        "version": "1.0.0",
        "description": "AI-powered trading predictions and financial education",
        "features": [
            "User authentication and profiles",
            "AI-powered stock predictions",
            "VADER sentiment analysis",
            "LSTM price forecasting",
            "Multiple subscription tiers",
            "Prediction accuracy tracking",
            "Bilingual support (EN/ES)"
        ],
        "subscription_tiers": [
            {
                "name": "free",
                "price": 0,
                "features": ["Financial education", "Market news"]
            },
            {
                "name": "conservative",
                "price": 3,
                "features": ["Basic AI predictions", "ETF recommendations", "10 predictions/day"]
            },
            {
                "name": "moderate", 
                "price": 5,
                "features": ["Advanced predictions", "Technical analysis", "25 predictions/day"]
            },
            {
                "name": "aggressive",
                "price": 8,
                "features": ["Full AI suite", "Options analysis", "50 predictions/day"]
            }
        ],
        "supported_languages": ["en", "es"],
        "contact": "support@traderblock.com"
    }


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": True,
            "message": exc.detail,
            "status_code": exc.status_code,
            "path": str(request.url)
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler"""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    
    if is_development():
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": True,
                "message": str(exc),
                "type": type(exc).__name__,
                "path": str(request.url)
            }
        )
    else:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": True,
                "message": "Internal server error",
                "path": str(request.url)
            }
        )


# Additional utility endpoints
@app.get("/api/status")
async def api_status():
    """Detailed API status"""
    return {
        "api_status": "operational",
        "database_status": "connected" if check_db_connection() else "disconnected",
        "ai_engine_status": "operational",
        "sentiment_analyzer": "VADER",
        "prediction_model": "LSTM + Technical Analysis",
        "uptime": time.time(),
        "environment": settings.environment,
        "features_enabled": {
            "user_registration": True,
            "ai_predictions": True,
            "sentiment_analysis": True,
            "subscription_tiers": True,
            "bilingual_support": True
        }
    }


@app.get("/api/supported-stocks")
async def get_supported_stocks():
    """Get list of supported stock symbols by tier"""
    return {
        "conservative": [
            {"symbol": "AAPL", "name": "Apple Inc.", "sector": "Technology"},
            {"symbol": "MSFT", "name": "Microsoft Corporation", "sector": "Technology"},
            {"symbol": "GOOGL", "name": "Alphabet Inc.", "sector": "Technology"},
            {"symbol": "JNJ", "name": "Johnson & Johnson", "sector": "Healthcare"},
            {"symbol": "PG", "name": "Procter & Gamble", "sector": "Consumer Goods"},
            {"symbol": "KO", "name": "Coca-Cola Company", "sector": "Consumer Staples"},
            {"symbol": "WMT", "name": "Walmart Inc.", "sector": "Consumer Staples"},
            {"symbol": "V", "name": "Visa Inc.", "sector": "Financial Services"}
        ],
        "moderate": [
            {"symbol": "TSLA", "name": "Tesla Inc.", "sector": "Automotive"},
            {"symbol": "NVDA", "name": "NVIDIA Corporation", "sector": "Technology"},
            {"symbol": "META", "name": "Meta Platforms Inc.", "sector": "Technology"},
            {"symbol": "NFLX", "name": "Netflix Inc.", "sector": "Entertainment"},
            {"symbol": "CRM", "name": "Salesforce Inc.", "sector": "Technology"},
            {"symbol": "ADBE", "name": "Adobe Inc.", "sector": "Technology"},
            {"symbol": "AMZN", "name": "Amazon.com Inc.", "sector": "E-commerce"}
        ],
        "aggressive": [
            {"symbol": "COIN", "name": "Coinbase Global Inc.", "sector": "Cryptocurrency"},
            {"symbol": "PLTR", "name": "Palantir Technologies", "sector": "Technology"},
            {"symbol": "ROKU", "name": "Roku Inc.", "sector": "Entertainment"},
            {"symbol": "SQ", "name": "Block Inc.", "sector": "Financial Technology"},
            {"symbol": "CRWD", "name": "CrowdStrike Holdings", "sector": "Cybersecurity"},
            {"symbol": "MSTR", "name": "MicroStrategy Inc.", "sector": "Business Intelligence"}
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=is_development(),
        log_level="info" if is_development() else "warning"
    )