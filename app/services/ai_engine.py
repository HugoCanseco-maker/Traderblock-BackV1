"""
AI Engine for sentiment analysis and stock predictions
Combines VADER sentiment analysis with LSTM price prediction
"""
import numpy as np
import pandas as pd
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import requests
from bs4 import BeautifulSoup
import re
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logger = logging.getLogger(__name__)


class VaderSentimentAnalyzer:
    """
    VADER sentiment analysis for financial text
    """
    
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        self.financial_lexicon = {
            # Positive financial terms
            'bullish': 0.5, 'rally': 0.4, 'surge': 0.6, 'moon': 0.7,
            'breakthrough': 0.5, 'outperform': 0.4, 'beat': 0.3,
            'strong': 0.3, 'growth': 0.4, 'profit': 0.5, 'revenue': 0.3,
            'earnings': 0.2, 'dividend': 0.3, 'upgrade': 0.5,
            
            # Negative financial terms
            'bearish': -0.5, 'crash': -0.7, 'plunge': -0.6, 'dump': -0.5,
            'decline': -0.4, 'loss': -0.4, 'debt': -0.3, 'risk': -0.3,
            'downgrade': -0.5, 'recession': -0.6, 'inflation': -0.4,
            'volatility': -0.3, 'correction': -0.4
        }
        
        # Update VADER lexicon with financial terms
        self.analyzer.lexicon.update(self.financial_lexicon)
    
    def analyze_text(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of text using VADER
        Returns compound score (-1 to 1)
        """
        if not text or not isinstance(text, str):
            return {"compound": 0.0, "pos": 0.0, "neu": 0.0, "neg": 0.0}
        
        # Clean text
        text = self._clean_financial_text(text)
        
        # Get VADER scores
        scores = self.analyzer.polarity_scores(text)
        
        return scores
    
    def _clean_financial_text(self, text: str) -> str:
        """Clean and preprocess financial text"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove special characters but keep important punctuation
        text = re.sub(r'[^\w\s!?.]', ' ', text)
        
        # Handle financial symbols (keep $AAPL format)
        text = re.sub(r'\$([A-Z]{1,5})', r'stock \1', text)
        
        # Normalize whitespace
        text = ' '.join(text.split())
        
        return text
    
    def get_reddit_sentiment(self, symbol: str, limit: int = 50) -> float:
        """
        Get sentiment from Reddit posts (simulated for MVP)
        In production, this would use Reddit API
        """
        # Simulated Reddit sentiment data
        # In production, you'd use PRAW (Python Reddit API Wrapper)
        sample_texts = [
            f"{symbol} is looking bullish today! Great earnings",
            f"I'm bearish on {symbol}, too much risk",
            f"{symbol} to the moon! Strong fundamentals",
            f"Concerned about {symbol} debt levels",
            f"{symbol} showing strong growth patterns"
        ]
        
        sentiments = []
        for text in sample_texts:
            sentiment = self.analyze_text(text)
            sentiments.append(sentiment['compound'])
        
        return np.mean(sentiments) if sentiments else 0.0
    
    def get_news_sentiment(self, symbol: str) -> float:
        """
        Get sentiment from financial news
        Scrapes Google News for the symbol
        """
        try:
            # Search for recent news about the stock
            search_url = f"https://www.google.com/search?q={symbol}+stock+news&tbm=nws"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            response = requests.get(search_url, headers=headers, timeout=10)
            if response.status_code != 200:
                logger.warning(f"Failed to fetch news for {symbol}")
                return 0.0
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract headlines and snippets
            news_texts = []
            for element in soup.find_all(['h3', 'span'], limit=20):
                text = element.get_text().strip()
                if text and len(text) > 10:
                    news_texts.append(text)
            
            if not news_texts:
                return 0.0
            
            # Analyze sentiment of all news texts
            sentiments = []
            for text in news_texts:
                sentiment = self.analyze_text(text)
                sentiments.append(sentiment['compound'])
            
            return np.mean(sentiments)
            
        except Exception as e:
            logger.error(f"Error getting news sentiment for {symbol}: {e}")
            return 0.0
    
    def get_combined_sentiment(self, symbol: str) -> Dict[str, float]:
        """
        Get combined sentiment from multiple sources
        """
        reddit_sentiment = self.get_reddit_sentiment(symbol)
        news_sentiment = self.get_news_sentiment(symbol)
        
        # Weighted average (news has higher weight)
        combined_sentiment = (news_sentiment * 0.7) + (reddit_sentiment * 0.3)
        
        return {
            "reddit_sentiment": reddit_sentiment,
            "news_sentiment": news_sentiment,
            "combined_sentiment": combined_sentiment,
            "sentiment_strength": abs(combined_sentiment),
            "sentiment_label": self._get_sentiment_label(combined_sentiment)
        }
    
    def _get_sentiment_label(self, score: float) -> str:
        """Convert sentiment score to label"""
        if score >= 0.3:
            return "Very Positive"
        elif score >= 0.1:
            return "Positive"
        elif score <= -0.3:
            return "Very Negative"
        elif score <= -0.1:
            return "Negative"
        else:
            return "Neutral"


class LSTMPredictor:
    """
    LSTM-based stock price prediction
    """
    
    def __init__(self, sequence_length: int = 60):
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler()
        self.model = None
        self.is_trained = False
    
    def get_stock_data(self, symbol: str, period: str = "1y") -> Optional[pd.DataFrame]:
        """Fetch stock data using yfinance"""
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period)
            
            if data.empty:
                logger.warning(f"No data found for {symbol}")
                return None
            
            return data
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {e}")
            return None
    
    def calculate_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators"""
        # Simple Moving Averages
        data['SMA_20'] = data['Close'].rolling(window=20).mean()
        data['SMA_50'] = data['Close'].rolling(window=50).mean()
        
        # RSI
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        ema_12 = data['Close'].ewm(span=12).mean()
        ema_26 = data['Close'].ewm(span=26).mean()
        data['MACD'] = ema_12 - ema_26
        
        # Bollinger Bands
        data['BB_Middle'] = data['Close'].rolling(window=20).mean()
        bb_std = data['Close'].rolling(window=20).std()
        data['BB_Upper'] = data['BB_Middle'] + (bb_std * 2)
        data['BB_Lower'] = data['BB_Middle'] - (bb_std * 2)
        
        # Volume indicators
        data['Volume_SMA'] = data['Volume'].rolling(window=20).mean()
        data['Volume_Ratio'] = data['Volume'] / data['Volume_SMA']
        
        return data
    
    def prepare_data(self, prices: np.array) -> Tuple[np.array, np.array]:
        """Prepare data for LSTM training"""
        # Scale the data
        scaled_data = self.scaler.fit_transform(prices.reshape(-1, 1))
        
        X, y = [], []
        for i in range(self.sequence_length, len(scaled_data)):
            X.append(scaled_data[i-self.sequence_length:i, 0])
            y.append(scaled_data[i, 0])
        
        return np.array(X), np.array(y)
    
    def simple_lstm_prediction(self, prices: np.array, days_ahead: int = 5) -> np.array:
        """
        Simple LSTM-like prediction using moving averages and trends
        (Simplified version for MVP without TensorFlow model training)
        """
        if len(prices) < self.sequence_length:
            # Not enough data, use simple trend
            recent_trend = (prices[-1] - prices[-min(10, len(prices))]) / min(10, len(prices))
            predictions = []
            last_price = prices[-1]
            
            for i in range(days_ahead):
                next_price = last_price * (1 + recent_trend * 0.1)  # Dampened trend
                predictions.append(next_price)
                last_price = next_price
            
            return np.array(predictions)
        
        # Use more sophisticated prediction with sufficient data
        recent_prices = prices[-self.sequence_length:]
        
        # Calculate various trends
        short_term_trend = (recent_prices[-5:].mean() - recent_prices[-10:-5].mean()) / recent_prices[-10:-5].mean()
        long_term_trend = (recent_prices[-20:].mean() - recent_prices[-40:-20].mean()) / recent_prices[-40:-20].mean()
        
        # Calculate volatility
        returns = np.diff(recent_prices) / recent_prices[:-1]
        volatility = np.std(returns)
        
        # Make predictions
        predictions = []
        last_price = prices[-1]
        
        for i in range(days_ahead):
            # Combine short and long term trends with decay
            trend_factor = (short_term_trend * 0.7 + long_term_trend * 0.3) * (0.8 ** i)
            
            # Add some randomness based on volatility
            noise_factor = np.random.normal(0, volatility * 0.5)
            
            # Calculate next price
            next_price = last_price * (1 + trend_factor + noise_factor)
            predictions.append(next_price)
            last_price = next_price
        
        return np.array(predictions)
    
    def predict(self, symbol: str, days_ahead: int = 5) -> Optional[Dict]:
        """
        Make price prediction for a symbol
        """
        # Get stock data
        data = self.get_stock_data(symbol)
        if data is None or len(data) < 50:
            return None
        
        # Calculate technical indicators
        data = self.calculate_technical_indicators(data)
        
        # Get prices
        prices = data['Close'].values
        
        # Make predictions
        predicted_prices = self.simple_lstm_prediction(prices, days_ahead)
        
        current_price = float(prices[-1])
        predicted_price = float(predicted_prices[-1])
        
        # Calculate additional metrics
        price_change = predicted_price - current_price
        price_change_pct = (price_change / current_price) * 100
        
        return {
            "current_price": current_price,
            "predicted_price": predicted_price,
            "predicted_prices": predicted_prices.tolist(),
            "price_change": price_change,
            "price_change_pct": price_change_pct,
            "prediction_days": days_ahead
        }


class TradingSignalGenerator:
    """
    Generate trading signals based on technical analysis and sentiment
    """
    
    def __init__(self):
        self.sentiment_analyzer = VaderSentimentAnalyzer()
        self.lstm_predictor = LSTMPredictor()
    
    def generate_signal(
        self, 
        symbol: str, 
        user_tier: str = "conservative"
    ) -> Optional[Dict]:
        """
        Generate comprehensive trading signal
        """
        try:
            # Get stock data
            data = self.lstm_predictor.get_stock_data(symbol)
            if data is None:
                return None
            
            # Calculate technical indicators
            data = self.lstm_predictor.calculate_technical_indicators(data)
            
            # Get price prediction
            price_prediction = self.lstm_predictor.predict(symbol)
            if price_prediction is None:
                return None
            
            # Get sentiment analysis
            sentiment_data = self.sentiment_analyzer.get_combined_sentiment(symbol)
            
            # Generate signal based on tier
            signal_data = self._calculate_signal(
                data, 
                price_prediction, 
                sentiment_data, 
                user_tier
            )
            
            return {
                **signal_data,
                **price_prediction,
                **sentiment_data,
                "symbol": symbol,
                "timestamp": datetime.utcnow().isoformat(),
                "user_tier": user_tier
            }
            
        except Exception as e:
            logger.error(f"Error generating signal for {symbol}: {e}")
            return None
    
    def _calculate_signal(
        self, 
        data: pd.DataFrame, 
        price_prediction: Dict, 
        sentiment_data: Dict, 
        user_tier: str
    ) -> Dict:
        """
        Calculate trading signal based on multiple factors
        """
        latest = data.iloc[-1]
        
        # Technical signals
        signals = []
        
        # Moving average signals
        if latest['Close'] > latest['SMA_20']:
            signals.append(("MA_BULLISH", 0.3))
        if latest['Close'] < latest['SMA_20']:
            signals.append(("MA_BEARISH", -0.3))
        
        # RSI signals
        if latest['RSI'] < 30:
            signals.append(("RSI_OVERSOLD", 0.4))
        elif latest['RSI'] > 70:
            signals.append(("RSI_OVERBOUGHT", -0.4))
        
        # Price prediction signal
        price_change_pct = price_prediction['price_change_pct']
        if price_change_pct > 2:
            signals.append(("PRICE_BULLISH", 0.5))
        elif price_change_pct < -2:
            signals.append(("PRICE_BEARISH", -0.5))
        
        # Sentiment signal
        sentiment_score = sentiment_data['combined_sentiment']
        signals.append(("SENTIMENT", sentiment_score * 0.4))
        
        # Calculate weighted signal based on tier
        weights = self._get_tier_weights(user_tier)
        
        total_signal = 0
        signal_explanations = []
        
        for signal_type, strength in signals:
            weight = weights.get(signal_type, 1.0)
            weighted_strength = strength * weight
            total_signal += weighted_strength
            
            if abs(weighted_strength) > 0.1:
                signal_explanations.append(f"{signal_type}: {strength:.2f}")
        
        # Determine final signal
        if total_signal > 0.3:
            signal = "BUY"
        elif total_signal < -0.3:
            signal = "SELL"
        else:
            signal = "HOLD"
        
        # Calculate confidence
        confidence = min(95, max(50, 70 + abs(total_signal) * 30))
        
        # Generate reasoning
        reasoning = f"Signal based on: {', '.join(signal_explanations[:3])}"
        
        return {
            "signal": signal,
            "confidence_score": confidence,
            "signal_strength": total_signal,
            "reasoning": reasoning,
            "technical_signals": dict(signals)
        }
    
    def _get_tier_weights(self, user_tier: str) -> Dict[str, float]:
        """Get signal weights based on user tier"""
        if user_tier == "conservative":
            return {
                "MA_BULLISH": 1.2, "MA_BEARISH": 1.2,
                "RSI_OVERSOLD": 0.8, "RSI_OVERBOUGHT": 0.8,
                "PRICE_BULLISH": 1.0, "PRICE_BEARISH": 1.0,
                "SENTIMENT": 0.6
            }
        elif user_tier == "moderate":
            return {
                "MA_BULLISH": 1.0, "MA_BEARISH": 1.0,
                "RSI_OVERSOLD": 1.0, "RSI_OVERBOUGHT": 1.0,
                "PRICE_BULLISH": 1.2, "PRICE_BEARISH": 1.2,
                "SENTIMENT": 0.8
            }
        else:  # aggressive
            return {
                "MA_BULLISH": 0.8, "MA_BEARISH": 0.8,
                "RSI_OVERSOLD": 1.2, "RSI_OVERBOUGHT": 1.2,
                "PRICE_BULLISH": 1.4, "PRICE_BEARISH": 1.4,
                "SENTIMENT": 1.0
            }


# Initialize the global trading engine
trading_engine = TradingSignalGenerator()