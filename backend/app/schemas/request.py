from pydantic import BaseModel, Field
from typing import Optional

class PredictRequestParams(BaseModel):
    category: str = Field(..., description="MVTec AD product category name")
    image_threshold: Optional[float] = Field(None, description="Override category image anomaly threshold")
    pixel_threshold: Optional[float] = Field(None, description="Override category pixel segmentation threshold")
