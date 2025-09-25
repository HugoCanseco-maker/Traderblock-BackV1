"""
Database connection and session management
"""
from sqlalchemy import create_engine, event
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
import logging
from .config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create SQLAlchemy engine
engine = create_engine(
    settings.database_url,
    poolclass=StaticPool,
    pool_pre_ping=True,  # Verify connections before use
    echo=settings.environment == "development",  # Log SQL queries in dev
    connect_args={} if "postgresql" in settings.database_url else {"check_same_thread": False}
)

# Create SessionLocal class
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create Base class for models
Base = declarative_base()


def get_db():
    """
    Dependency function to get database session
    Used with FastAPI Depends()
    """
    db = SessionLocal()
    try:
        yield db
    except Exception as e:
        logger.error(f"Database session error: {e}")
        db.rollback()
        raise
    finally:
        db.close()


def init_db():
    """
    Initialize database tables
    Call this on startup
    """
    try:
        # Import all models to register them
        from .models import user, prediction, stock, education
        
        # Create all tables
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created successfully")
        
        # Populate initial data
        _populate_initial_data()
        
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise


def _populate_initial_data():
    """
    Populate database with initial data (stocks, etc.)
    """
    from .models.stock import Stock
    
    db = SessionLocal()
    try:
        # Check if stocks already exist
        existing_stocks = db.query(Stock).count()
        if existing_stocks > 0:
            logger.info("Initial stock data already exists")
            return
        
        # Popular stocks to add
        initial_stocks = [
            {"symbol": "AAPL", "company_name": "Apple Inc.", "sector": "Technology"},
            {"symbol": "MSFT", "company_name": "Microsoft Corporation", "sector": "Technology"},
            {"symbol": "GOOGL", "company_name": "Alphabet Inc.", "sector": "Technology"},
            {"symbol": "AMZN", "company_name": "Amazon.com Inc.", "sector": "Consumer Discretionary"},
            {"symbol": "TSLA", "company_name": "Tesla Inc.", "sector": "Consumer Discretionary"},
            {"symbol": "META", "company_name": "Meta Platforms Inc.", "sector": "Technology"},
            {"symbol": "NVDA", "company_name": "NVIDIA Corporation", "sector": "Technology"},
            {"symbol": "JPM", "company_name": "JPMorgan Chase & Co.", "sector": "Financial Services"},
            {"symbol": "JNJ", "company_name": "Johnson & Johnson", "sector": "Healthcare"},
            {"symbol": "V", "company_name": "Visa Inc.", "sector": "Financial Services"},
            {"symbol": "PG", "company_name": "Procter & Gamble Co.", "sector": "Consumer Staples"},
            {"symbol": "UNH", "company_name": "UnitedHealth Group Inc.", "sector": "Healthcare"},
            {"symbol": "HD", "company_name": "Home Depot Inc.", "sector": "Consumer Discretionary"},
            {"symbol": "MA", "company_name": "Mastercard Inc.", "sector": "Financial Services"},
            {"symbol": "BAC", "company_name": "Bank of America Corp.", "sector": "Financial Services"},
        ]
        
        # Add stocks to database
        for stock_data in initial_stocks:
            stock = Stock(**stock_data)
            db.add(stock)
        
        db.commit()
        logger.info(f"Added {len(initial_stocks)} initial stocks to database")
        
    except Exception as e:
        logger.error(f"Failed to populate initial data: {e}")
        db.rollback()
    finally:
        db.close()


def check_db_connection():
    """
    Check if database connection is working
    """
    try:
        from sqlalchemy import text
        db = SessionLocal()
        db.execute(text("SELECT 1"))
        db.close()
        logger.info("Database connection successful")
        return True
    except Exception as e:
        logger.error(f"Database connection failed: {e}")
        return False


# Event listeners for connection management
@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    """Set SQLite pragma for better performance (if using SQLite)"""
    if "sqlite" in settings.database_url:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


@event.listens_for(engine, "engine_connect")
def receive_engine_connect(conn, branch):
    """Log database connections"""
    if settings.environment == "development":
        logger.debug("Database connection established")