from fastapi import APIRouter
from app.schemas.response import CategoryListResponse, CategoryInfo
from app.inference.model_manager import model_manager
from app.config.settings import settings

router = APIRouter()

@router.get("/categories", response_model=CategoryListResponse)
@router.get("/api/categories", response_model=CategoryListResponse)
def get_categories():
    categories_info = []
    for detail in settings.category_details:
        cat_id = detail["id"] if isinstance(detail, dict) else detail
        is_loaded = model_manager.is_category_loaded(cat_id)
        ref_count = 0
        if is_loaded:
            meta = model_manager.get_model_metadata(cat_id)
            ref_count = meta.get("reference_image_count", 15)
            
        cat_cfg = settings.get_category_config(cat_id)
        img_t, pix_t = settings.get_category_threshold(cat_id)
        benchmarks = cat_cfg.get("benchmark_metrics", None)

        categories_info.append(CategoryInfo(
            id=cat_id,
            name=detail.get("name", cat_id.capitalize()) if isinstance(detail, dict) else cat_id.capitalize(),
            type=detail.get("type", "object") if isinstance(detail, dict) else "object",
            description=detail.get("description", f"MVTec AD category {cat_id}") if isinstance(detail, dict) else "",
            memory_bank_loaded=is_loaded,
            reference_count=ref_count,
            image_threshold=img_t,
            pixel_threshold=pix_t,
            benchmark_metrics=benchmarks
        ))
    return CategoryListResponse(categories=categories_info)
