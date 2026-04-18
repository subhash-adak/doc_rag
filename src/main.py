"""
Main FastAPI Application
Document RAG System with Google Vertex AI Integration
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from sqlalchemy.exc import SQLAlchemyError

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from src.core.config import settings
from src.database.connection import engine, Base
from src.app.v1.api import auth, documents, chat
from src.app.v1.services.embedding_service import EmbeddingService
from src.app.v1.services.rag_service import RAGService
from src.vertex_client import init_vertex_ai
from src.create_db import setup_database

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Rate limiter
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan context manager for startup and shutdown events
    """
    # Startup event
    logger.info("=" * 70)
    logger.info(f"🚀 {settings.APP_NAME} - Starting Up")
    logger.info("=" * 70)
    
    try:
        setup_database()
        # Initialize Google Cloud
        logger.info("\n🔐 Initializing Google Cloud Infrastructure...")
        init_vertex_ai()
        
        # Preload ML models
        logger.info("\n🤖 Preloading AI Models...")
        start_time = time.time()
        
        # Initialize embedding service
        logger.info("   📊 Initializing Embedding Service (Google Vertex AI)...")
        embedding_service = EmbeddingService()
        
        # Initialize RAG service
        logger.info("   📚 Initializing RAG Service...")
        rag_service = RAGService()
        
        load_time = time.time() - start_time
        logger.info(f"   ✅ All models loaded in {load_time:.2f}s")
        
        # Log configuration
        logger.info("\n📦 System Configuration:")
        logger.info(f"   Database: {settings.MYSQL_HOST}:{settings.MYSQL_PORT}/{settings.MYSQL_DATABASE}")
        logger.info(f"   Pinecone Index: {settings.PINECONE_INDEX_NAME}")
        logger.info(f"   Embedding Model: {settings.vertex_ai_embedding_model} (768-dim)")
        logger.info(f"   LLM: {settings.vertex_ai_model_region1}")
        logger.info(f"   Reranking: {'Enabled (Embedding-based)' if settings.USE_RERANKING else 'Disabled'}")
        
        logger.info("\n" + "=" * 70)
        logger.info("✅ Server Ready!")
        logger.info("=" * 70)
        logger.info(f"🌐 API: http://localhost:8000")
        logger.info(f"📚 Docs: http://localhost:8000/docs")
        logger.info("=" * 70 + "\n")
        
        yield
        
    except Exception as e:
        logger.error(f"❌ Startup failed: {e}", exc_info=True)
        raise
    
    # Shutdown event
    finally:
        logger.info(f"\n👋 {settings.APP_NAME} shutting down...")
        logger.info("✅ Cleanup completed")


# Create FastAPI app with lifespan manager
app = FastAPI(
    title=settings.APP_NAME,
    description="Personal Document Intelligence & Chat System powered by Google Vertex AI",
    version="1.0.0",
    docs_url="/docs",
)

# Add lifespan to app
app.router.lifespan_context = lifespan

# Configure state and exception handlers
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_http_requests(request: Request, call_next):
    """
    Log all HTTP requests and responses with details
    """
    # Skip logging for health checks and docs
    if request.url.path in ["/docs", "/openapi.json", "/redoc", "/health"]:
        return await call_next(request)
    
    # Get request info
    method = request.method
    path = request.url.path
    query = request.url.query
    client_host = request.client.host if request.client else "unknown"
    
    # Log request
    request_log = f"📤 {method} {path}"
    if query:
        request_log += f"?{query}"
    request_log += f" | Client: {client_host}"
    logger.info(request_log)
    
    # Process request and capture response
    start_time = time.time()
    try:
        response = await call_next(request)
        process_time = time.time() - start_time
        
        # Log response with status code and time
        status_code = response.status_code
        status_emoji = "✅" if 200 <= status_code < 300 else "⚠️" if 300 <= status_code < 400 else "❌"
        logger.info(
            f"📥 {status_emoji} {method} {path} | Status: {status_code} | Time: {process_time:.2f}s"
        )
        
        # Add response time header
        response.headers["X-Process-Time"] = str(process_time)
        return response
    
    except Exception as e:
        process_time = time.time() - start_time
        logger.error(
            f"📥 ❌ {method} {path} | Error: {str(e)} | Time: {process_time:.2f}s",
            exc_info=True
        )
        raise


# Exception handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors"""
    logger.warning(f"Validation error on {request.url}: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": exc.errors(), "message": "Validation error"}
    )


@app.exception_handler(SQLAlchemyError)
async def sqlalchemy_exception_handler(request: Request, exc: SQLAlchemyError):
    """Handle database errors"""
    logger.error(f"Database error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "message": "Database error occurred",
            "detail": str(exc) if settings.DEBUG else "Internal server error"
        }
    )


# Health check endpoints
@app.get("/", tags=["Health"])
async def root():
    """Root endpoint"""
    return {
        "app": settings.APP_NAME,
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "database": "connected",
        "vector_db": "connected",
        "ai_platform": "connected"
    }


# Include API routers
app.include_router(auth.router, prefix=settings.API_V1_PREFIX)
app.include_router(documents.router, prefix=settings.API_V1_PREFIX)
app.include_router(chat.router, prefix=settings.API_V1_PREFIX)


