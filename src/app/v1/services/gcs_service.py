"""
Google Cloud Storage service for handling file uploads and downloads
"""
from google.cloud import storage
from google.oauth2 import service_account
import os
from typing import Optional
from datetime import datetime
import io

from src.core.config import settings


class GCSService:
    """Handle all GCS operations"""
    
    def __init__(self):
        """Initialize GCS client with credentials"""
        if settings.USE_GCS:
            # Use service account credentials
            credentials = service_account.Credentials.from_service_account_file(
                settings.GCS_CREDENTIALS_PATH
            )
            self.client = storage.Client(
                credentials=credentials,
                project=settings.GCS_PROJECT_ID
            )
            self.bucket = self.client.bucket(settings.GCS_BUCKET_NAME)
        else:
            self.client = None
            self.bucket = None
    
    def upload_file(self, file_content: bytes, destination_blob_name: str) -> str:
        """
        Upload a file to GCS bucket
        
        Args:
            file_content: File content as bytes
            destination_blob_name: Path/name in GCS (e.g., 'user_id/document_id.pdf')
        
        Returns:
            GCS path (gs://bucket/path)
        """
        try:
            blob = self.bucket.blob(destination_blob_name)
            blob.upload_from_string(file_content)
            
            gcs_path = f"gs://{settings.GCS_BUCKET_NAME}/{destination_blob_name}"
            print(f"✅ File uploaded to GCS: {gcs_path}")
            return gcs_path
        
        except Exception as e:
            raise Exception(f"Error uploading file to GCS: {str(e)}")
    
    def upload_file_from_path(self, local_file_path: str, destination_blob_name: str) -> str:
        """
        Upload a file from local path to GCS
        
        Args:
            local_file_path: Path to local file
            destination_blob_name: Path/name in GCS
        
        Returns:
            GCS path
        """
        try:
            blob = self.bucket.blob(destination_blob_name)
            blob.upload_from_filename(local_file_path)
            
            gcs_path = f"gs://{settings.GCS_BUCKET_NAME}/{destination_blob_name}"
            print(f"✅ File uploaded to GCS: {gcs_path}")
            return gcs_path
        
        except Exception as e:
            raise Exception(f"Error uploading file from path to GCS: {str(e)}")
    
    def download_file(self, blob_name: str) -> bytes:
        """
        Download file content from GCS
        
        Args:
            blob_name: Path in GCS (without gs:// prefix)
        
        Returns:
            File content as bytes
        """
        try:
            blob = self.bucket.blob(blob_name)
            return blob.download_as_bytes()
        
        except Exception as e:
            raise Exception(f"Error downloading file from GCS: {str(e)}")
    
    def download_to_temp_file(self, blob_name: str, temp_file_path: str) -> str:
        """
        Download file from GCS to temporary local file
        Useful for processing with libraries that need file paths
        
        Args:
            blob_name: Path in GCS
            temp_file_path: Local temp file path
        
        Returns:
            Path to downloaded temp file
        """
        try:
            blob = self.bucket.blob(blob_name)
            blob.download_to_filename(temp_file_path)
            print(f"📥 File downloaded from GCS to: {temp_file_path}")
            return temp_file_path
        
        except Exception as e:
            raise Exception(f"Error downloading file from GCS to temp: {str(e)}")
    
    def delete_file(self, blob_name: str) -> bool:
        """
        Delete file from GCS
        
        Args:
            blob_name: Path in GCS
        
        Returns:
            True if deleted successfully
        """
        try:
            blob = self.bucket.blob(blob_name)
            blob.delete()
            print(f"🗑️  File deleted from GCS: {blob_name}")
            return True
        
        except Exception as e:
            raise Exception(f"Error deleting file from GCS: {str(e)}")
    
    def file_exists(self, blob_name: str) -> bool:
        """
        Check if file exists in GCS
        
        Args:
            blob_name: Path in GCS
        
        Returns:
            True if file exists
        """
        try:
            blob = self.bucket.blob(blob_name)
            return blob.exists()
        
        except Exception as e:
            raise Exception(f"Error checking file existence in GCS: {str(e)}")
    
    def get_file_size(self, blob_name: str) -> int:
        """
        Get file size in GCS
        
        Args:
            blob_name: Path in GCS
        
        Returns:
            File size in bytes
        """
        try:
            blob = self.bucket.blob(blob_name)
            blob.reload()
            return blob.size
        
        except Exception as e:
            raise Exception(f"Error getting file size from GCS: {str(e)}")
    
    def generate_gcs_blob_name(self, user_id: str, document_id: str, file_ext: str) -> str:
        """
        Generate standardized GCS blob name
        Format: documents/{user_id}/{document_id}.{ext}
        
        Args:
            user_id: User ID
            document_id: Document ID
            file_ext: File extension (e.g., 'pdf')
        
        Returns:
            Blob name for GCS
        """
        return f"documents/{user_id}/{document_id}.{file_ext.lower()}"
    
    def list_user_files(self, user_id: str) -> list:
        """
        List all files for a user in GCS
        
        Args:
            user_id: User ID
        
        Returns:
            List of blob names
        """
        try:
            prefix = f"documents/{user_id}/"
            blobs = self.client.list_blobs(settings.GCS_BUCKET_NAME, prefix=prefix)
            return [blob.name for blob in blobs]
        
        except Exception as e:
            raise Exception(f"Error listing files from GCS: {str(e)}")
