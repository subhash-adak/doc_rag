"""
Embedding Service Module
Handles text embeddings using Google Vertex AI API
"""

import logging
from typing import List
import asyncio

from src.core.config import settings
from src.vertex_client import get_client
from google.cloud import aiplatform
from google.genai import types

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Embedding service using Google Vertex AI.
    
    Features:
    - Singleton pattern for resource efficiency
    - Async embedding generation
    - Batch processing support
    - Production-grade error handling and logging
    
    Model: text-embedding-005 (768 dimensions)
    """
    
    _instance = None
    _client = None
    
    def __new__(cls):
        """Singleton pattern to initialize client only once"""
        if cls._instance is None:
            cls._instance = super(EmbeddingService, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        """Initialize Vertex AI client (initializes only once)"""
        if EmbeddingService._client is None:
            logger.info("📊 Initializing Google Vertex AI Embedding Service...")
            logger.info(f"   Model: {settings.vertex_ai_embedding_model}")
            logger.info(f"   Dimension: {settings.embedding_model_dimension}")
            
            # Get the Vertex AI client
            try:
                EmbeddingService._client = get_client("region1")
                logger.info("✅ Embedding Service initialized successfully")
            except Exception as e:
                logger.error(f"❌ Failed to initialize embedding service: {e}", exc_info=True)
                raise
    
    @property
    def client(self):
        """Get the Vertex AI client"""
        return EmbeddingService._client
    
    async def create_embedding(self, text: str) -> List[float]:
        """
        Create embedding for single text (async).
        
        Args:
            text: Input text to embed
            
        Returns:
            List of floats (embedding vector)
            
        Raises:
            ValueError: If text is empty
            Exception: If embedding generation fails
        """
        try:
            if not text or not text.strip():
                raise ValueError("Text cannot be empty")
            
            # Call Google Vertex AI embedding API asynchronously
            response = await self._embed_text_async(text)
            return response
        
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"❌ Error creating embedding: {e}", exc_info=True)
            raise
    
    async def _embed_text_async(self, text: str) -> List[float]:
        """
        Helper method to embed text using async Google API.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        try:
            response = await self.client.aio.models.embed_content(
                model=settings.vertex_ai_embedding_model,
                contents=text,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY"
                ),
            )

            # Google GenAI/Vertex returns embeddings in response.embeddings
            if hasattr(response, 'embeddings') and response.embeddings:
                return response.embeddings[0].values
            else:
                raise ValueError("Invalid response format from Google Vertex AI")
                
        except Exception as e:
            logger.error(f"❌ Async embedding failed: {e}", exc_info=True)
            raise
    
    async def create_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Create embeddings for multiple texts with batch processing (async).
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts to process at once (default: 32)
            
        Returns:
            List of embedding vectors
            
        Raises:
            Exception: If batch embedding fails
        """
        try:
            if not texts:
                return []
            
            logger.info(f"🧮 Creating embeddings for {len(texts)} texts (batch_size={batch_size})...")
            
            # Process in batches
            embeddings = []
            total_batches = (len(texts) + batch_size - 1) // batch_size
            
            for batch_idx, i in enumerate(range(0, len(texts), batch_size), 1):
                batch = texts[i:i + batch_size]
                logger.debug(f"   Processing batch {batch_idx}/{total_batches} ({len(batch)} texts)")
                
                # Embed each text in batch
                batch_embeddings = []
                for text in batch:
                    if text and text.strip():
                        try:
                            embedding = await self.create_embedding(text)
                            batch_embeddings.append(embedding)
                        except Exception as e:
                            logger.warning(f"   ⚠️  Failed to embed text (length: {len(text)}): {e}")
                            # Add zero vector as fallback
                            batch_embeddings.append([0.0] * settings.embedding_model_dimension)
                    else:
                        # For empty texts, add zero vector
                        batch_embeddings.append([0.0] * settings.embedding_model_dimension)
                
                embeddings.extend(batch_embeddings)
            
            logger.info(f"✅ Created {len(embeddings)} embeddings successfully")
            return embeddings
        
        except Exception as e:
            logger.error(f"❌ Batch embedding failed: {e}", exc_info=True)
            raise
    
    async def create_query_embedding(self, query: str) -> List[float]:
        """
        Create embedding for search query (async).
        
        Args:
            query: Query text
            
        Returns:
            Embedding vector
        """
        logger.debug(f"Creating query embedding (length: {len(query)})")
        return await self.create_embedding(query)
