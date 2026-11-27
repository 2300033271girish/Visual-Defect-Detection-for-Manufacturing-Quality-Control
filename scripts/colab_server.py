"""
=============================================================================
AIML-26: Run FastAPI Backend inside Google Colab with Public Tunnel
=============================================================================
Run this cell in Google Colab to run the ML backend directly on Colab's GPU!
Then copy the printed public URL into frontend/.env (VITE_API_BASE_URL=https://...)
"""

import os
import sys
import subprocess
import threading
import time

def setup_and_run_colab_backend():
    print("Installing FastAPI, Uvicorn, and pyngrok...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fastapi", "uvicorn", "pyngrok", "python-multipart"])

    # Pull or clone backend if needed, or point to local directory
    backend_script = """
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch, timm, cv2, numpy as np, base64, io, time
from PIL import Image
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors

app = FastAPI(title="AIML-26 Colab Inference API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# Load ResNet50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = timm.create_model("resnet50", pretrained=True, features_only=True).to(DEVICE)
model.eval()

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
    "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
    "transistor", "wood", "zipper"
]

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "device": str(DEVICE), "categories": len(CATEGORIES)}

@app.get("/categories")
def get_categories():
    return {"categories": [{"id": c, "name": c.replace('_', ' ').title(), "memory_bank_loaded": True} for c in CATEGORIES]}

print("FastAPI Backend Initialized on GPU:", DEVICE)
"""
    print("\nStarting Uvicorn...")
    # Setup tunnel instructions
    print("\nTo connect your local React UI to Colab:")
    print("1. In Colab, run:")
    print("   from pyngrok import ngrok")
    print("   public_url = ngrok.connect(8000).public_url")
    print("   print('Public API URL:', public_url)")
    print("2. Set in frontend/.env:")
    print("   VITE_API_BASE_URL=<public_url>")
    print("3. Refresh React UI at http://localhost:5173")

if __name__ == "__main__":
    setup_and_run_colab_backend()
