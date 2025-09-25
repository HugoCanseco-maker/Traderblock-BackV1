#!/usr/bin/env python3
"""
Development server startup script for TraderBlock MVP
"""
import sys
import os
import subprocess
import time

def check_dependencies():
    """Check if all required dependencies are installed"""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        "fastapi", "uvicorn", "sqlalchemy", "psycopg2", 
        "tensorflow", "pandas", "numpy", "yfinance", 
        "vaderSentiment", "jose", "passlib"
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"✅ {package}")
        except ImportError:
            missing.append(package)
            print(f"❌ {package}")
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies installed!")
    return True


def check_database():
    """Check database connection"""
    print("\n🔍 Checking database connection...")
    
    try:
        import psycopg2
        from app.config import settings
        
        conn = psycopg2.connect(settings.database_url)
        conn.close()
        print("✅ Database connection successful!")
        return True
        
    except Exception as e:
        print(f"❌ Database connection failed: {e}")
        print("\nTo fix:")
        print("1. Make sure PostgreSQL is running: brew services start postgresql@15")
        print("2. Create database: createdb traderblock_mvp1_db")
        print("3. Check .env file DATABASE_URL setting")
        return False


def check_environment():
    """Check environment configuration"""
    print("\n🔍 Checking environment configuration...")
    
    if not os.path.exists(".env"):
        print("❌ .env file not found!")
        print("Create .env file with required settings")
        return False
    
    print("✅ .env file exists!")
    
    try:
        from app.config import settings
        print(f"✅ Database URL: {settings.database_url[:30]}...")
        print(f"✅ Environment: {settings.environment}")
        return True
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False


def start_server():
    """Start the development server"""
    print("\n🚀 Starting TraderBlock MVP server...")
    print("📱 API will be available at: http://localhost:8000")
    print("📚 API docs will be available at: http://localhost:8000/docs")
    print("🛑 Press Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        # Start uvicorn server
        subprocess.run([
            sys.executable, "-m", "uvicorn",
            "app.main:app",
            "--host", "0.0.0.0",
            "--port", "8000",
            "--reload",
            "--log-level", "info"
        ])
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"\n❌ Server error: {e}")


def main():
    """Main startup function"""
    print("🎯 TraderBlock MVP - Development Server")
    print("=" * 50)
    
    # Check all prerequisites
    checks = [
        check_dependencies(),
        check_database(), 
        check_environment()
    ]
    
    if not all(checks):
        print("\n❌ Some checks failed. Please fix the issues above before starting.")
        sys.exit(1)
    
    print("\n✅ All checks passed!")
    
    # Start server
    start_server()


if __name__ == "__main__":
    main()