import logging
import json
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional

class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_data: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage()
        }
        if hasattr(record, "extra_fields"):
            log_data.update(record.extra_fields)
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data)

def setup_logger(name: str = "AIML-26") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
    return logger

logger = setup_logger()

def log_prediction(
    request_id: str,
    category: str,
    model_version: str,
    img_dimensions: tuple,
    processing_time_ms: float,
    prediction: str,
    anomaly_score: float,
    threshold: float,
    latency_breakdown: Dict[str, float],
    error: Optional[str] = None
):
    extra = {
        "extra_fields": {
            "request_id": request_id,
            "category": category,
            "model_version": model_version,
            "image_width": img_dimensions[0],
            "image_height": img_dimensions[1],
            "processing_time_ms": processing_time_ms,
            "prediction": prediction,
            "anomaly_score": round(float(anomaly_score), 4),
            "threshold": round(float(threshold), 4),
            "latency_breakdown": latency_breakdown,
            "error": error
        }
    }
    if error:
        logger.error(f"Prediction failed for request {request_id}", extra=extra)
    else:
        logger.info(f"Prediction completed for {category} [{prediction}]", extra=extra)
