import io
import os
import cv2
import numpy as np
from PIL import Image
from typing import Tuple

def load_image_bytes(image_bytes: bytes) -> Image.Image:
    """Safely converts raw image bytes into PIL RGB Image."""
    try:
        image = Image.open(io.BytesIO(image_bytes))
        return image.convert("RGB")
    except Exception as e:
        raise ValueError(f"Failed to decode image bytes: {str(e)}")

def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    """Converts PIL RGB Image to OpenCV BGR ndarray."""
    rgb_arr = np.array(pil_img)
    return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)

def cv2_to_pil(cv2_img: np.ndarray) -> Image.Image:
    """Converts OpenCV BGR ndarray to PIL RGB Image."""
    rgb_arr = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_arr)

def save_static_image(image_arr: np.ndarray, output_path: str) -> None:
    """Saves OpenCV numpy array image to static output path."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, image_arr)
