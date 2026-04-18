from pydantic_settings import BaseSettings
from typing import List
import os

class Settings(BaseSettings):
    # App
    APP_NAME: str 
    DEBUG: bool 
    API_V1_PREFIX: str 
    
    # MySQL
    MYSQL_HOST: str
    MYSQL_PORT: int 
    MYSQL_USER: str
    MYSQL_PASSWORD: str
    MYSQL_DATABASE: str
    
    @property
    def DATABASE_URL(self) -> str:
        return f"mysql+mysqlconnector://{self.MYSQL_USER}:{self.MYSQL_PASSWORD}@{self.MYSQL_HOST}:{self.MYSQL_PORT}/{self.MYSQL_DATABASE}"
    
    # JWT
    SECRET_KEY: str
    ALGORITHM: str 
    ACCESS_TOKEN_EXPIRE_MINUTES: int 
    
    # Pinecone
    PINECONE_API_KEY: str
    PINECONE_ENVIRONMENT: str 
    PINECONE_INDEX_NAME: str 
    PINECONE_NAMESPACE: str 
    
    # File Upload
    UPLOAD_DIR: str 
    MAX_FILE_SIZE_MB: int 
    ALLOWED_EXTENSIONS: str 
    
    # Google Cloud Storage
    USE_GCS: bool = True
    GCS_BUCKET_NAME: str
    GCS_PROJECT_ID: str
    GCS_CREDENTIALS_PATH: str = "src/solar-century-492018-b4-2b5a78182cc6.json"
    
    @property
    def MAX_FILE_SIZE(self) -> int:
        return self.MAX_FILE_SIZE_MB * 1024 * 1024
    
    @property
    def ALLOWED_EXTENSIONS_LIST(self) -> List[str]:
        return self.ALLOWED_EXTENSIONS.split(',')
    
    # Chunking
    CHUNK_SIZE: int 
    CHUNK_OVERLAP: int 

    # Reranking
    USE_RERANKING: bool 

    google_cloud_project_id: str = "solar-century-492018-b4"
    vertex_ai_region1: str = "eu-west2"
    vertex_ai_region2: str = "eu-west4"
    vertex_ai_model_region1: str = "gemini-2.5-flash"
    vertex_ai_model_region2: str = "gemini-2.5-flash-lite"
    vertex_ai_model_region3: str = "gemini-2.5-flash-lite"
    vertex_ai_model_region4: str = "gemini-2.5-flash"
    vertex_ai_embedding_model: str = "text-embedding-005"
    embedding_model_dimension: int = 768
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# Create settings instance
settings = Settings()

# Create upload directory if not using GCS
if not settings.USE_GCS:
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)