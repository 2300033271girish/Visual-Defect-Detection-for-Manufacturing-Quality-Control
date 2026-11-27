from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import os

from app.config.settings import settings
from app.api.routes_health import router as health_router
from app.api.routes_categories import router as categories_router
from app.api.routes_predict import router as predict_router
from app.api.routes_metrics import router as metrics_router
from app.utils.logging_utils import logger

app = FastAPI(
    title="AIML-26 — Visual Defect Detection API",
    description="Production Inference & Quality Control System for MVTec AD Anomaly Detection (CP1) & Defect Localization (CP2)",
    version="1.0.0"
)

# Enable CORS for Frontend UI
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static directory for rendered output images
os.makedirs(settings.static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")

# Include Routers
app.include_router(health_router, tags=["Health"])
app.include_router(categories_router, tags=["Categories"])
app.include_router(predict_router, tags=["Inference"])
app.include_router(metrics_router, tags=["Metrics"])

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled Global Error at {request.url.path}: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "detail": str(exc),
            "degraded_mode": True
        }
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True
    )
