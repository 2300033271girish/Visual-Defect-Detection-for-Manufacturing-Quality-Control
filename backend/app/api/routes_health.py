from fastapi import APIRouter
from app.schemas.response import HealthResponse
from app.inference.model_manager import model_manager
from app.config.settings import settings

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
def get_health_status():
    loaded_cats = model_manager.get_loaded_categories()
    has_loaded = len(loaded_cats) > 0
    status_str = "ok" if has_loaded else "degraded"
    
    return HealthResponse(
        status=status_str,
        model_loaded=has_loaded,
        version=settings.model_version,
        loaded_categories=loaded_cats
    )
