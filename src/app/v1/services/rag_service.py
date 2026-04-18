

from sqlalchemy.orm import Session
from typing import List, Dict, Optional
import time
import uuid
from datetime import datetime
import asyncio

from src.core.config import settings
from src.app.v1.services.embedding_service import EmbeddingService
from src.app.v1.services.pinecone_service import PineconeService
from src.app.v1.models.database import UserStats
from src.vertex_client import get_client, get_model, GenerateContentConfig
from src.vertex_fallback import call_flash

class RAGService:
    """
    RAG (Retrieval Augmented Generation) Service using:
    - Google Vertex AI for LLM
    - Google Vertex AI for embeddings  
    - Google Vertex AI for reranking (using cross-encoder)
    - Pinecone for vector storage
    """
    
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.pinecone_service = PineconeService()
        print("✅ RAG Service initialized with Google Vertex AI")
    
    async def query(
        self,
        user_id: str,
        query_text: str,
        document_ids: Optional[List[str]] = None,
        top_k: int = 5,
        use_reranking: bool = True,
        db: Session = None
    ) -> Dict:
        start_time = time.time()
        
        try:
            query_embedding = await self.embedding_service.create_query_embedding(query_text)
            
            # ⭐ Get more results if reranking is enabled
            search_k = top_k * 4 if use_reranking else top_k
            
            matches = self.pinecone_service.query_similar(
                user_id=user_id,
                query_embedding=query_embedding,
                top_k=min(search_k, 20),
                document_ids=document_ids
            )
            
            if not matches or len(matches) == 0:
                return {
                    "query": query_text,
                    "answer": "I couldn't find any relevant information in your documents to answer this question.",
                    "sources": [],
                    "confidence": 0.0,
                    "reranked": False,
                    "response_time_ms": int((time.time() - start_time) * 1000)
                }
            
            # ⭐ Rerank if we have 3+ results and reranking is enabled
            reranked = False
            if use_reranking and len(matches) >= 3:
                initial_count = len(matches)
                matches = await self._rerank_results(query_text, matches, top_k)
                reranked = True
                print(f"✅ Reranked {initial_count} results down to {len(matches)}")
            else:
                # Just take top_k without reranking
                matches = matches[:top_k]
                if use_reranking:
                    print(f"⚠️  Reranking skipped: only {len(matches)} results (need 3+)")
            
            context_parts = []
            sources = []
            
            for match in matches:
                chunk_text = self._get_full_chunk_text(match, db)
                context_parts.append(chunk_text)
                
                sources.append({
                    "document_id": match.metadata['document_id'],
                    "filename": match.metadata['filename'],
                    "chunk_index": match.metadata['chunk_index'],
                    "page_number": match.metadata.get('page_number'),
                    "score": float(match.score),
                    "preview": match.metadata['chunk_text'][:150] + "..."
                })
            
            context = "\n\n---\n\n".join(context_parts)
            answer = await self._generate_answer(query_text, context)
            
            top_scores = [match.score for match in matches[:3]]
            confidence = sum(top_scores) / len(top_scores) if top_scores else 0.0
            
            response_time_ms = int((time.time() - start_time) * 1000)
            
            # Update user stats only
            if db:
                try:
                    user_stats = db.query(UserStats).filter(UserStats.user_id == user_id).first()
                    if user_stats:
                        user_stats.total_queries += 1
                        user_stats.last_activity = datetime.utcnow()
                        db.commit()
                except Exception as e:
                    print(f"⚠️  Could not update user stats: {e}")
                    db.rollback()
            
            return {
                "query": query_text,
                "answer": answer,
                "sources": sources,
                "confidence": float(confidence),
                "reranked": reranked,
                "response_time_ms": response_time_ms
            }
        
        except Exception as e:
            print(f"❌ Error in RAG query: {e}")
            import traceback
            traceback.print_exc()
            
            return {
                "query": query_text,
                "answer": f"An error occurred while processing your query: {str(e)}",
                "sources": [],
                "confidence": 0.0,
                "reranked": False,
                "response_time_ms": int((time.time() - start_time) * 1000)
            }
    
    async def _rerank_results(self, query: str, matches: List, top_k: int) -> List:
        """Rerank results using Google Vertex AI's embedding similarity (async)"""
        try:
            # Create query embedding for semantic similarity scoring
            query_embedding = await self.embedding_service.create_embedding(query)
            
            # Score each match based on semantic similarity to query
            scored_matches = []
            for match in matches:
                chunk_text = match.metadata.get('chunk_text', '')
                if chunk_text:
                    # Get embedding for document chunk
                    chunk_embedding = await self.embedding_service.create_embedding(chunk_text)
                    
                    # Calculate cosine similarity between query and chunk embeddings
                    similarity = self._cosine_similarity(query_embedding, chunk_embedding)
                    
                    # Combine with original Pinecone score (70% semantic, 30% vector search)
                    original_score = float(match.score) if hasattr(match, 'score') else 0.0
                    combined_score = (similarity * 0.7) + (original_score * 0.3)
                    
                    scored_matches.append((match, combined_score))
            
            # Sort by combined score (descending) and return top_k
            scored_matches.sort(key=lambda x: x[1], reverse=True)
            return [match for match, score in scored_matches[:top_k]]
            
        except Exception as e:
            print(f"⚠️  Reranking failed: {e}, falling back to original order")
            return matches[:top_k]
    
    @staticmethod
    def _cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two embedding vectors"""
        import math
        
        if not vec1 or not vec2:
            return 0.0
        
        # Ensure same length
        min_len = min(len(vec1), len(vec2))
        vec1 = vec1[:min_len]
        vec2 = vec2[:min_len]
        
        # Calculate dot product
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        
        # Calculate magnitudes
        mag1 = math.sqrt(sum(a * a for a in vec1))
        mag2 = math.sqrt(sum(b * b for b in vec2))
        
        if mag1 == 0 or mag2 == 0:
            return 0.0
        
        return dot_product / (mag1 * mag2)
    
    def _get_full_chunk_text(self, match, db: Session) -> str:
        """Get full chunk text from MySQL (Pinecone only has 200 char preview)"""
        if db:
            try:
                from src.app.v1.models.database import DocumentChunk
                chunk = db.query(DocumentChunk).filter(
                    DocumentChunk.document_id == match.metadata['document_id'],
                    DocumentChunk.chunk_index == match.metadata['chunk_index']
                ).first()
                if chunk:
                    return chunk.chunk_text
            except Exception as e:
                print(f"⚠️  Could not fetch full chunk text: {e}")
        
        # Fallback to preview
        return match.metadata['chunk_text']
    
    async def _generate_answer(self, query: str, context: str) -> str:
        """Generate answer using Google Vertex AI LLM"""
        system_prompt = """You are a helpful AI assistant that answers questions based on the provided document context.

Rules:
1. ONLY use information from the provided context
2. If the context doesn't contain enough information to answer, say "I don't have enough information in the documents to answer that question."
3. Be concise and accurate
4. If you reference specific information, mention which document or section it came from
5. Use a professional but friendly tone"""

        user_prompt = f"""Context from documents:

{context}

---

Question: {query}

Please provide a clear and concise answer based on the context above."""

        try:
            # Await async Vertex AI call
            response = await call_flash(
                prompt=user_prompt,
                config=GenerateContentConfig(
                    temperature=0.3,
                    max_output_tokens=4096,
                    top_p=0.9
                )
            )

            # Extract text safely from nested response structure
            answer = None
            try:
                # Try direct text attribute first
                if hasattr(response, 'text') and response.text:
                    answer = response.text
                # Try candidates path: response.candidates[0].content.parts[0].text
                elif hasattr(response, 'candidates') and response.candidates:
                    candidate = response.candidates[0]
                    if hasattr(candidate, 'content') and candidate.content:
                        content = candidate.content
                        if hasattr(content, 'parts') and content.parts and len(content.parts) > 0:
                            part = content.parts[0]
                            if hasattr(part, 'text') and part.text:
                                answer = part.text
                        # Check for finish_reason indicating truncation
                        if not answer:
                            finish_reason = getattr(candidate, 'finish_reason', None)
                            if finish_reason:
                                print(f"⚠️  Response truncated (finish_reason: {finish_reason})")
                # Fallback: don't convert to string, raise error to trigger fallback
                if not answer:
                    print(f"⚠️  No extractable text found in response")
                    answer = ""
            except Exception as extract_err:
                print(f"⚠️  Error extracting response: {extract_err}")
                answer = ""
            
            answer = answer.strip() if answer else ""
            if not answer:
                raise ValueError("Empty response from Vertex AI")
            return answer
        except Exception as e:
            print(f"❌ Error generating answer with Vertex AI: {e}")
            return f"Error generating answer: {str(e)}"