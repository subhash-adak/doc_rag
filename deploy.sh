#!/bin/bash
# Cloud Run Deployment Script for doc-rag

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
PROJECT_ID="${1:-}"
REGION="${2:-us-central1}"
SERVICE_NAME="doc-rag"

# Functions
print_header() {
    echo -e "\n${GREEN}================================${NC}"
    echo -e "${GREEN}$1${NC}"
    echo -e "${GREEN}================================${NC}\n"
}

print_error() {
    echo -e "${RED}❌ Error: $1${NC}"
    exit 1
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

# Check prerequisites
check_prerequisites() {
    print_header "Checking Prerequisites"
    
    command -v gcloud >/dev/null 2>&1 || print_error "gcloud CLI not installed"
    command -v docker >/dev/null 2>&1 || print_error "Docker not installed"
    
    print_success "gcloud CLI found"
    print_success "Docker found"
}

# Validate input
if [ -z "$PROJECT_ID" ]; then
    print_error "Usage: ./deploy.sh <PROJECT_ID> [REGION]"
fi

# Get current project
CURRENT_PROJECT=$(gcloud config get-value project 2>/dev/null || echo "")

if [ "$CURRENT_PROJECT" != "$PROJECT_ID" ]; then
    print_warning "Current project is $CURRENT_PROJECT, switching to $PROJECT_ID"
    gcloud config set project "$PROJECT_ID" || print_error "Failed to set project"
fi

# Main deployment flow
check_prerequisites

print_header "Building and Deploying to Cloud Run"

echo "Project ID: $PROJECT_ID"
echo "Region: $REGION"
echo "Service: $SERVICE_NAME"
echo ""

# Confirm deployment
read -p "Continue with deployment? (y/N) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    print_warning "Deployment cancelled"
    exit 0
fi

# Enable APIs
print_header "Enabling Required APIs"
gcloud services enable run.googleapis.com || print_error "Failed to enable Cloud Run API"
gcloud services enable containerregistry.googleapis.com || print_error "Failed to enable Container Registry API"
print_success "APIs enabled"

# Deploy using gcloud
print_header "Deploying to Cloud Run"

gcloud run deploy "$SERVICE_NAME" \
    --source . \
    --platform managed \
    --region "$REGION" \
    --allow-unauthenticated \
    --cpu 1 \
    --memory 512Mi \
    --timeout 3600 \
    --max-instances 100 \
    --set-env-vars=\
"DATABASE_URL=mysql+pymysql://user:password@host:3306/doc_rag,\
PINECONE_API_KEY=your-key,\
VERTEX_AI_PROJECT_ID=$PROJECT_ID,\
USE_GCS=True,\
GCS_BUCKET_NAME=doc-rag-v1,\
GCS_PROJECT_ID=$PROJECT_ID" || print_error "Deployment failed"

print_success "Deployment completed!"

# Get service URL
print_header "Service Information"
SERVICE_URL=$(gcloud run services describe "$SERVICE_NAME" --region "$REGION" --format 'value(status.url)')
echo -e "${GREEN}Service URL: $SERVICE_URL${NC}"
echo -e "${GREEN}Docs URL: $SERVICE_URL/docs${NC}"

# View logs
print_header "Recent Logs"
echo "To view logs, run:"
echo "  gcloud run logs read $SERVICE_NAME --limit 50 --region $REGION"
