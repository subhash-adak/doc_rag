from src.main import app
from src.core.config import settings

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.main:app",
        reload=settings.DEBUG
    )