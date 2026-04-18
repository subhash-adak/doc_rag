@echo off
REM Cloud Run Deployment Script for doc-rag (Windows)
REM Usage: deploy.bat <PROJECT_ID> [REGION]

setlocal enabledelayedexpansion

set "PROJECT_ID=%1"
set "REGION=%2"
if "!REGION!"=="" set "REGION=us-central1"
set "SERVICE_NAME=doc-rag"

REM Check if project ID is provided
if "!PROJECT_ID!"=="" (
    echo.
    echo Error: Project ID is required
    echo Usage: deploy.bat ^<PROJECT_ID^> [REGION]
    echo.
    exit /b 1
)

echo.
echo ================================
echo Cloud Run Deployment - doc-rag
echo ================================
echo.
echo Project ID: !PROJECT_ID!
echo Region: !REGION!
echo Service: !SERVICE_NAME!
echo.

REM Check if gcloud is installed
where gcloud >nul 2>nul
if !errorlevel! neq 0 (
    echo Error: gcloud CLI not found. Please install Google Cloud SDK.
    exit /b 1
)

REM Set project
echo Setting Google Cloud project...
call gcloud config set project !PROJECT_ID!
if !errorlevel! neq 0 (
    echo Error: Failed to set project
    exit /b 1
)

REM Enable APIs
echo.
echo Enabling required APIs...
call gcloud services enable run.googleapis.com
call gcloud services enable containerregistry.googleapis.com

REM Deploy
echo.
echo Deploying to Cloud Run...
call gcloud run deploy !SERVICE_NAME! ^
    --source . ^
    --platform managed ^
    --region !REGION! ^
    --allow-unauthenticated ^
    --cpu 1 ^
    --memory 512Mi ^
    --timeout 3600 ^
    --max-instances 100 ^
    --set-env-vars="DATABASE_URL=mysql+pymysql://user:password@host:3306/doc_rag,PINECONE_API_KEY=your-key,VERTEX_AI_PROJECT_ID=!PROJECT_ID!,USE_GCS=True,GCS_BUCKET_NAME=doc-rag-v1,GCS_PROJECT_ID=!PROJECT_ID!"

if !errorlevel! neq 0 (
    echo Error: Deployment failed
    exit /b 1
)

echo.
echo ================================
echo Deployment completed successfully!
echo ================================
echo.

REM Get service URL
for /f "delims=" %%A in ('gcloud run services describe !SERVICE_NAME! --region !REGION! --format "value(status.url)" 2^>nul') do set "SERVICE_URL=%%A"

if not "!SERVICE_URL!"=="" (
    echo Service URL: !SERVICE_URL!
    echo Docs URL: !SERVICE_URL!/docs
) else (
    echo Run the following to get service details:
    echo   gcloud run services describe !SERVICE_NAME! --region !REGION!
)

echo.
echo To view logs, run:
echo   gcloud run logs read !SERVICE_NAME! --limit 50 --region !REGION!
echo.
