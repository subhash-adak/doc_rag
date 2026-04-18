
from sqlalchemy import create_engine, text
from src.database.connection import engine, Base
from src.app.v1.models.database import User, Document, DocumentChunk, ChatSession, ChatMessage, UserStats
from src.core.config import settings
import mysql.connector
from mysql.connector import Error

def create_database():
    """Create the database if it doesn't exist"""
    try:
        # Parse database URL to get connection details
        # Format: mysql+mysqlconnector://user:password@host:port/database
        db_url = settings.DATABASE_URL
        
        # Extract credentials from URL
        # mysql+mysqlconnector://user:password@host:port/database
        url_parts = db_url.replace("mysql+mysqlconnector://", "").split("@")
        credentials = url_parts[0].split(":")
        username = credentials[0]
        password = credentials[1]
        
        host_parts = url_parts[1].split("/")
        host_port = host_parts[0].split(":")
        host = host_port[0]
        port = int(host_port[1]) if len(host_port) > 1 else 3306
        database_name = host_parts[1]
        
        print(f"\n🔐 Connecting to MySQL at {host}:{port}...")
        
        # Connect to MySQL without specifying database
        connection = mysql.connector.connect(
            host=host,
            port=port,
            user=username,
            password=password
        )
        
        cursor = connection.cursor()
        
        # Create database if not exists
        print(f"📦 Creating database '{database_name}' if it doesn't exist...")
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{database_name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        print(f"✅ Database '{database_name}' ready!")
        
        cursor.close()
        connection.close()
        
    except Error as e:
        print(f"❌ MySQL Error: {e}")
        raise
    except Exception as e:
        print(f"❌ Error creating database: {e}")
        raise


def init_db():
    """Create all database tables"""
    print("🔧 Creating database tables...")
    
    try:
        Base.metadata.create_all(bind=engine)
        print("✅ Database tables created successfully!")
        print("\nTables created:")
        print("  - users")
        print("  - documents")
        print("  - document_chunks")
        print("  - user_stats")
        print("  - chat_sessions")
        print("  - chat_messages")
        
    except Exception as e:
        print(f"❌ Error creating tables: {e}")
        raise


def setup_database():
    """Complete database setup: create DB and tables"""
    print("\n" + "="*60)
    print("🚀 Setting up database...")
    print("="*60)
    
    try:
        # Step 1: Create database
        create_database()
        
        # Step 2: Create tables
        init_db()
        
        print("\n" + "="*60)
        print("✅ Database setup completed successfully!")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n❌ Database setup failed: {e}\n")
        raise


# if __name__ == "__main__":
#     setup_database()
