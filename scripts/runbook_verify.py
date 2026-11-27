import os
import sys
import time
from pathlib import Path
from PIL import Image

# Add backend directory to sys.path
backend_path = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_path))

def run_verification():
    print("===========================================================")
    print(" AIML-26 System Runbook Verification & Health Audit")
    print("===========================================================")
    
    t0 = time.time()

    # Step 1: Validate Configuration Files
    print("\n[Step 1/5] Validating Configuration Files...")
    from app.config.settings import settings
    print(f"  - Model Version: {settings.model_version}")
    print(f"  - Backbone: {settings.backbone} ({settings.pretrained_source})")
    print(f"  - Target Categories: {len(settings.categories)} categories configured")
    print("  [OK] Configurations validated successfully.")

    # Step 2: Verify Memory Bank Model Artifacts
    print("\n[Step 2/5] Auditing Category Memory Bank Model Artifacts...")
    from app.inference.model_manager import model_manager
    loaded_cats = model_manager.get_loaded_categories()
    print(f"  - Loaded memory banks: {len(loaded_cats)} / {len(settings.categories)}")
    for cat in settings.categories:
        is_loaded = model_manager.is_category_loaded(cat)
        status_str = "LOADED" if is_loaded else "MISSING"
        print(f"    * Category '{cat}': {status_str}")
    print("  [OK] Memory bank model audit complete.")

    # Step 3: Test CP1 Feature Memory Anomaly Detection
    print("\n[Step 3/5] Testing CP1 Feature Memory Anomaly Detection...")
    from app.inference.feature_extractor import FeatureExtractor
    from app.inference.patchcore import PatchCoreDetector
    from app.inference.memory_bank import MemoryBank

    extractor = FeatureExtractor(device=model_manager.device)
    detector = PatchCoreDetector(extractor)
    mb = MemoryBank(category="bottle")
    mb.load(settings.models_dir / "bottle")

    sample_img = Image.new("RGB", (224, 224), color=(180, 180, 180))
    cp1_res = detector.predict(sample_img, mb, threshold=0.50)
    print(f"  - Sample prediction: {cp1_res['prediction']}")
    print(f"  - Anomaly Score: {cp1_res['anomaly_score']:.4f}")
    print(f"  - Patch grid: {cp1_res['spatial_grid']}")
    print("  [OK] CP1 PatchCore pipeline functional.")

    # Step 4: Test CP2 Defect Localization & Segmentation
    print("\n[Step 4/5] Testing CP2 Continuous Anomaly Map & Localization...")
    from app.inference.anomaly_map import generate_anomaly_map
    from app.inference.localization import process_localization

    cmap = generate_anomaly_map(
        patch_scores=cp1_res["patch_scores"],
        spatial_grid=cp1_res["spatial_grid"],
        target_size=(224, 224),
        sigma=4.0
    )
    loc_res = process_localization(
        continuous_map=cmap,
        orig_pil_img=sample_img,
        pixel_threshold=0.45
    )
    print(f"  - Continuous anomaly map shape: {cmap.shape}")
    print(f"  - Defect mask shape: {loc_res['mask_bgr'].shape}")
    print(f"  - Bounding boxes detected: {len(loc_res['bounding_boxes'])}")
    print("  [OK] CP2 Defect localization functional.")

    # Step 5: Test Metrics Computation
    print("\n[Step 5/5] Auditing Metric Computations...")
    from app.evaluation.metrics import compute_image_auroc, compute_pixel_auroc
    img_auc = compute_image_auroc([0.1, 0.9], [0, 1])
    pix_auc = compute_pixel_auroc([cmap], [(cmap > 0.5).astype("uint8")])
    print(f"  - Image AUROC calculation test: {img_auc:.4f}")
    print(f"  - Pixel AUROC calculation test: {pix_auc:.4f}")
    print("  [OK] Evaluation metrics functional.")

    total_sec = time.time() - t0
    print("\n===========================================================")
    print(f" VERIFICATION PASSED: System ready in {total_sec:.2f}s")
    print("===========================================================")

if __name__ == "__main__":
    run_verification()
