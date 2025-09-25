"""
AI Predictions API routes
"""
from datetime import datetime, timedelta
from typing import List, Optional
from fastapi import APIRouter, HTTPException, status, Depends, BackgroundTasks
from sqlalchemy.orm import Session
from pydantic import BaseModel
from ..database import get_db
from ..models.user import User
from ..models.prediction import Prediction
from ..models.stock import Stock
from ..core.security import get_current_user, require_subscription
from ..services.ai_engine import trading_engine
from ..config import settings
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/predictions", tags=["predictions"])


# Pydantic models
class PredictionRequest(BaseModel):
    symbol: str
    timeframe: str = "5 days"

class PredictionResponse(BaseModel):
    id: int
    symbol: str
    company_name: Optional[str]
    current_price: float
    predicted_price: float
    confidence_score: float
    signal: str
    timeframe: str
    reasoning: str
    sentiment_score: Optional[float]
    price_change_percentage: float
    target_date: str
    days_until_target: int
    created_at: str
    is_evaluated: bool
    is_accurate: Optional[bool]

class BulkPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_count: int
    user_tier: str
    daily_limit: int
    predictions_used_today: int

class AccuracyMetrics(BaseModel):
    total_predictions: int
    accurate_predictions: int
    accuracy_rate: float
    by_signal: dict
    by_timeframe: dict


@router.get("/", response_model=List[PredictionResponse])
async def get_user_predictions(
    limit: int = 20,
    offset: int = 0,
    symbol: Optional[str] = None,
    current_user: User = Depends(require_subscription("conservative")),
    db: Session = Depends(get_db)
):
    """Get user's prediction history"""
    
    query = db.query(Prediction).filter(Prediction.user_id == current_user.id)
    
    if symbol:
        query = query.filter(Prediction.symbol == symbol.upper())
    
    predictions = query.order_by(Prediction.created_at.desc()).offset(offset).limit(limit).all()
    
    return [_prediction_to_response(pred) for pred in predictions]


@router.post("/generate", response_model=BulkPredictionResponse)
async def generate_predictions(
    background_tasks: BackgroundTasks,
    symbols: Optional[List[str]] = None,
    current_user: User = Depends(require_subscription("conservative")),
    db: Session = Depends(get_db)
):
    """Generate new AI predictions for user"""
    
    # Check daily limit
    today = datetime.utcnow().date()
    today_predictions = db.query(Prediction).filter(
        Prediction.user_id == current_user.id,
        Prediction.created_at >= today
    ).count()
    
    daily_limit = current_user.max_predictions_per_day
    if today_predictions >= daily_limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Daily prediction limit reached ({daily_limit})"
        )
    
    # Get symbols to analyze
    if not symbols:
        symbols = _get_default_symbols_for_tier(current_user.subscription_tier)
    
    # Limit symbols based on remaining quota
    remaining_quota = daily_limit - today_predictions
    symbols = symbols[:remaining_quota]
    
    # Generate predictions in background
    background_tasks.add_task(
        _generate_predictions_background,
        current_user.id,
        symbols,
        current_user.subscription_tier,
        db
    )
    
    # Return existing predictions while new ones generate
    recent_predictions = db.query(Prediction).filter(
        Prediction.user_id == current_user.id
    ).order_by(Prediction.created_at.desc()).limit(10).all()
    
    return BulkPredictionResponse(
        predictions=[_prediction_to_response(pred) for pred in recent_predictions],
        total_count=len(recent_predictions),
        user_tier=current_user.subscription_tier,
        daily_limit=daily_limit,
        predictions_used_today=today_predictions
    )


@router.get("/{prediction_id}", response_model=PredictionResponse)
async def get_prediction(
    prediction_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get specific prediction by ID"""
    
    prediction = db.query(Prediction).filter(
        Prediction.id == prediction_id,
        Prediction.user_id == current_user.id
    ).first()
    
    if not prediction:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction not found"
        )
    
    return _prediction_to_response(prediction)


@router.post("/single", response_model=PredictionResponse)
async def generate_single_prediction(
    request: PredictionRequest,
    current_user: User = Depends(require_subscription("conservative")),
    db: Session = Depends(get_db)
):
    """Generate single prediction for specific symbol"""
    
    # Check daily limit
    today = datetime.utcnow().date()
    today_predictions = db.query(Prediction).filter(
        Prediction.user_id == current_user.id,
        Prediction.created_at >= today
    ).count()
    
    if today_predictions >= current_user.max_predictions_per_day:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Daily prediction limit reached"
        )
    
    # Validate symbol
    symbol = request.symbol.upper()
    if not _is_valid_symbol(symbol):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid stock symbol"
        )
    
    # Generate prediction
    try:
        signal_data = trading_engine.generate_signal(symbol, current_user.subscription_tier)
        if not signal_data:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to generate prediction for this symbol"
            )
        
        # Save prediction to database
        prediction = _save_prediction_to_db(
            current_user.id,
            symbol,
            signal_data,
            request.timeframe,
            db
        )
        
        return _prediction_to_response(prediction)
        
    except Exception as e:
        logger.error(f"Error generating prediction for {symbol}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error generating prediction"
        )


@router.get("/accuracy/metrics", response_model=AccuracyMetrics)
async def get_accuracy_metrics(
    current_user: User = Depends(require_subscription("conservative")),
    db: Session = Depends(get_db)
):
    """Get prediction accuracy metrics for user"""
    
    evaluated_predictions = db.query(Prediction).filter(
        Prediction.user_id == current_user.id,
        Prediction.is_evaluated == True
    ).all()
    
    if not evaluated_predictions:
        return AccuracyMetrics(
            total_predictions=0,
            accurate_predictions=0,
            accuracy_rate=0.0,
            by_signal={},
            by_timeframe={}
        )
    
    total = len(evaluated_predictions)
    accurate = sum(1 for p in evaluated_predictions if p.is_accurate)
    accuracy_rate = (accurate / total) * 100
    
    # Group by signal type
    by_signal = {}
    for signal in ["BUY", "SELL", "HOLD"]:
        signal_preds = [p for p in evaluated_predictions if p.signal == signal]
        if signal_preds:
            signal_accurate = sum(1 for p in signal_preds if p.is_accurate)
            by_signal[signal] = (signal_accurate / len(signal_preds)) * 100
    
    # Group by timeframe
    by_timeframe = {}
    for timeframe in ["1 day", "3 days", "5 days", "1 week"]:
        tf_preds = [p for p in evaluated_predictions if p.timeframe == timeframe]
        if tf_preds:
            tf_accurate = sum(1 for p in tf_preds if p.is_accurate)
            by_timeframe[timeframe] = (tf_accurate / len(tf_preds)) * 100
    
    return AccuracyMetrics(
        total_predictions=total,
        accurate_predictions=accurate,
        accuracy_rate=accuracy_rate,
        by_signal=by_signal,
        by_timeframe=by_timeframe
    )


@router.post("/evaluate")
async def evaluate_predictions(
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Evaluate predictions that are due for evaluation"""
    
    # Get predictions ready for evaluation
    due_predictions = db.query(Prediction).filter(
        Prediction.user_id == current_user.id,
        Prediction.is_evaluated == False,
        Prediction.target_date <= datetime.utcnow()
    ).all()
    
    if not due_predictions:
        return {"message": "No predictions ready for evaluation"}
    
    # Evaluate in background
    background_tasks.add_task(_evaluate_predictions_background, due_predictions, db)
    
    return {"message": f"Evaluating {len(due_predictions)} predictions"}


# Helper functions
def _prediction_to_response(prediction: Prediction) -> PredictionResponse:
    """Convert Prediction model to response format"""
    return PredictionResponse(
        id=prediction.id,
        symbol=prediction.symbol,
        company_name=prediction.company_name,
        current_price=prediction.current_price,
        predicted_price=prediction.predicted_price,
        confidence_score=prediction.confidence_score,
        signal=prediction.signal,
        timeframe=prediction.timeframe,
        reasoning=prediction.reasoning or "",
        sentiment_score=prediction.sentiment_score,
        price_change_percentage=prediction.price_change_percentage,
        target_date=prediction.target_date.isoformat(),
        days_until_target=prediction.days_until_target,
        created_at=prediction.created_at.isoformat(),
        is_evaluated=prediction.is_evaluated,
        is_accurate=prediction.is_accurate
    )


def _get_default_symbols_for_tier(tier: str) -> List[str]:
    """Get default symbols based on subscription tier"""
    base_symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
    
    if tier == "conservative":
        return base_symbols + ["JNJ", "PG", "KO", "WMT"]
    elif tier == "moderate":
        return base_symbols + ["NVDA", "META", "NFLX", "CRM", "ADBE"]
    else:  # aggressive
        return base_symbols + ["COIN", "PLTR", "ROKU", "SQ", "CRWD", "MSTR"]


def _is_valid_symbol(symbol: str) -> bool:
    """Validate if symbol exists and is tradeable"""
    import yfinance as yf
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        return info and "symbol" in info
    except:
        return False


def _save_prediction_to_db(
    user_id: int,
    symbol: str,
    signal_data: dict,
    timeframe: str,
    db: Session
) -> Prediction:
    """Save prediction to database"""
    
    # Calculate target date based on timeframe
    timeframe_days = {
        "1 day": 1,
        "3 days": 3,
        "5 days": 5,
        "1 week": 7
    }
    days = timeframe_days.get(timeframe, 5)
    target_date = datetime.utcnow() + timedelta(days=days)
    
    # Get company name
    company_name = _get_company_name(symbol)
    
    prediction = Prediction(
        user_id=user_id,
        symbol=symbol,
        company_name=company_name,
        current_price=signal_data["current_price"],
        predicted_price=signal_data["predicted_price"],
        confidence_score=signal_data["confidence_score"],
        signal=signal_data["signal"],
        timeframe=timeframe,
        reasoning=signal_data["reasoning"],
        sentiment_score=signal_data.get("combined_sentiment"),
        target_date=target_date,
        model_version="v1.0"
    )
    
    db.add(prediction)
    db.commit()
    db.refresh(prediction)
    
    return prediction


def _get_company_name(symbol: str) -> str:
    """Get company name for symbol"""
    import yfinance as yf
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        return info.get("longName", symbol)
    except:
        return symbol


async def _generate_predictions_background(
    user_id: int,
    symbols: List[str],
    tier: str,
    db: Session
):
    """Background task to generate predictions"""
    try:
        for symbol in symbols:
            signal_data = trading_engine.generate_signal(symbol, tier)
            if signal_data:
                _save_prediction_to_db(user_id, symbol, signal_data, "5 days", db)
        
        logger.info(f"Generated {len(symbols)} predictions for user {user_id}")
        
    except Exception as e:
        logger.error(f"Error in background prediction generation: {e}")


async def _evaluate_predictions_background(predictions: List[Prediction], db: Session):
    """Background task to evaluate predictions"""
    import yfinance as yf
    
    try:
        for prediction in predictions:
            # Get current price
            ticker = yf.Ticker(prediction.symbol)
            current_price = ticker.history(period="1d")["Close"].iloc[-1]
            
            # Evaluate accuracy
            prediction.evaluate_accuracy(float(current_price))
        
        db.commit()
        logger.info(f"Evaluated {len(predictions)} predictions")
        
    except Exception as e:
        logger.error(f"Error evaluating predictions: {e}")