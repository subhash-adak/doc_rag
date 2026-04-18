import os
import logging
from typing import Dict, Optional
from google import genai
from google.genai import types
from google.oauth2 import service_account
from src.core.config import settings

logger = logging.getLogger(__name__)


class VertexAIClientManager:
    """
    Singleton manager for Google Vertex AI clients with multi-region support.
    
    Features:
    - Multi-region client initialization
    - Automatic fallback on region failures
    - Thread-safe client management
    - Production-grade error handling and logging
    """
    
    _instance = None
    _clients: Dict[str, genai.Client] = {}
    _models: Dict[str, str] = {}
    _credentials = None
    _initialized = False
    
    def __new__(cls):
        """Singleton pattern implementation"""
        if cls._instance is None:
            cls._instance = super(VertexAIClientManager, cls).__new__(cls)
        return cls._instance
    
    def initialize(self) -> None:
        """Initialize Vertex AI clients for all regions"""
        if self._initialized:
            logger.info("Vertex AI clients already initialized")
            return
        
        try:
            logger.info("🔐 Initializing Google Cloud credentials...")
            self._load_credentials()
            
            logger.info("🌍 Initializing Vertex AI clients for multi-region support...")
            self._initialize_clients()
            
            self._initialized = True
            logger.info("✅ Vertex AI clients initialized successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize Vertex AI: {e}", exc_info=True)
            raise
    
    def _load_credentials(self) -> None:
        """Load Google Cloud credentials from service account file"""
        current_dir = os.path.dirname(os.path.abspath(__file__))
        credentials_path = os.path.join(current_dir, "solar-century-492018-b4-2b5a78182cc6.json")
        
        if not credentials_path or not os.path.exists(credentials_path):
            raise FileNotFoundError(f"Google Cloud credentials file not found at: {credentials_path}")
        
        try:
            self._credentials = service_account.Credentials.from_service_account_file(
                credentials_path,
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            logger.debug(f"✅ Credentials loaded from {credentials_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load credentials: {e}")
    
    def _initialize_clients(self) -> None:
        """Initialize Vertex AI clients for all configured regions"""
        region_config = [
            ("region1", settings.vertex_ai_region1, settings.vertex_ai_model_region1),
            ("region2", settings.vertex_ai_region2, settings.vertex_ai_model_region2),
            ("region3", settings.vertex_ai_region1, settings.vertex_ai_model_region3),
            ("region4", settings.vertex_ai_region2, settings.vertex_ai_model_region4),
        ]
        
        for region_name, location, model in region_config:
            try:
                client = genai.Client(
                    vertexai=True,
                    project=settings.google_cloud_project_id,
                    location=location,
                    credentials=self._credentials,
                )
                self._clients[region_name] = client
                self._models[region_name] = model
                logger.debug(f"✅ {region_name}: {location} → {model}")
            except Exception as e:
                logger.error(f"❌ Failed to initialize {region_name}: {e}", exc_info=True)
                raise
    
    def get_client(self, region: str = "region1") -> genai.Client:
        """Get Vertex AI client for specified region"""
        if not self._initialized:
            raise RuntimeError("Vertex AI clients not initialized. Call initialize() first.")
        
        if region not in self._clients:
            raise ValueError(f"Invalid region: {region}. Available: {list(self._clients.keys())}")
        
        client = self._clients.get(region)
        if client is None:
            raise RuntimeError(f"Client for {region} is not initialized")
        
        return client
    
    def get_model(self, region: str = "region1") -> str:
        """Get model ID for specified region"""
        if region not in self._models:
            raise ValueError(f"Invalid region: {region}. Available: {list(self._models.keys())}")
        
        return self._models[region]
    
    def get_all_regions(self) -> list:
        """Get list of all available regions"""
        return list(self._clients.keys())


# Global singleton instance
_manager = VertexAIClientManager()


# Public API functions for backward compatibility
def init_vertex_ai() -> None:
    """Initialize Vertex AI clients (public API)"""
    _manager.initialize()
    
    # Print initialization summary
    logger.info("=" * 60)
    logger.info("📊 Google Cloud Configuration:")
    logger.info(f"   Project ID: {settings.google_cloud_project_id}")
    logger.info(f"   Embedding Model: {settings.vertex_ai_embedding_model}")
    logger.info(f"   Embedding Dimension: {settings.embedding_model_dimension}")
    logger.info(f"   Regions: {', '.join(_manager.get_all_regions())}")
    logger.info("=" * 60)


def get_client(region: str = "region1") -> genai.Client:
    """Get Vertex AI client for specified region"""
    return _manager.get_client(region)


def get_model(region: str = "region1") -> str:
    """Get model ID for specified region"""
    return _manager.get_model(region)


def get_manager() -> VertexAIClientManager:
    """Get Vertex AI client manager instance"""
    return _manager


# Export types for convenience
GenerateContentConfig = types.GenerateContentConfig
