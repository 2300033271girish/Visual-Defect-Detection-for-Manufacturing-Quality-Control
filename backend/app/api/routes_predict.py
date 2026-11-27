from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from typing import Optional
from app.schemas.response import PredictResponse
from app.inference.model_manager import model_manager

router = APIRouter()

@router.post("/predict", response_model=PredictResponse)
async def predict_anomaly(
    file: UploadFile = File(..., description="Target image file for defect inspection"),
    category: str = Form(..., description="MVTec AD category ID (e.g. bottle, cable)"),
    image_threshold: Optional[float] = Form(None, description="Optional override for image anomaly threshold"),
    pixel_threshold: Optional[float] = Form(None, description="Optional override for pixel localization threshold")
):
    if not file or not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No image file provided in upload request."
        )

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes)."
        )

    try:
        result = model_manager.predict(
            category=category.lower().strip(),
            image_bytes=image_bytes,
            filename=file.filename,
            override_img_thresh=image_threshold,
            override_pix_thresh=pixel_threshold
        )
        return PredictResponse(**result)
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference pipeline execution error: {str(e)}"
        )
