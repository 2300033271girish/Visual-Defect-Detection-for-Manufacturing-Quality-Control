import os, sys, cv2, time
import numpy as np
from PIL import Image
from pathlib import Path

sys.path.insert(0, 'c:/Users/giris/OneDrive/Desktop/capstoe/AIML-26/backend')
from app.inference.feature_extractor import FeatureExtractor
from app.inference.memory_bank import MemoryBank
from app.inference.patchcore import PatchCoreDetector
from app.inference.anomaly_map import get_anomaly_map_from_patch_scores

extractor = FeatureExtractor(device='cpu')
detector = PatchCoreDetector(extractor)
mb = MemoryBank(category='bottle', memory_bank_dir=Path('c:/Users/giris/OneDrive/Desktop/capstoe/AIML-26/backend/models/bottle'))

test_root = 'c:/Users/giris/OneDrive/Desktop/archive (8)/bottle/test'
gt_root = 'c:/Users/giris/OneDrive/Desktop/archive (8)/bottle/ground_truth'

# Test 1: Good bottle 059.png
good_path = 'c:/Users/giris/OneDrive/Desktop/archive (8)/bottle/train/good/059.png'
pil_good = Image.open(good_path).convert('RGB')
res_good = detector.predict(pil_good, mb, threshold=0.78)
print('=== 1. Normal Bottle (059.png) ===')
print(f'  Anomaly score: {res_good["anomaly_score"]:.4f}')
print(f'  Prediction (thresh=0.78): {res_good["prediction"]}')

# Test 2: broken_large 000.png with Ground Truth
defect_path = os.path.join(test_root, 'broken_large', '000.png')
gt_path = os.path.join(gt_root, 'broken_large', '000_mask.png')
pil_def = Image.open(defect_path).convert('RGB')
img_bgr = cv2.imread(defect_path)
h_orig, w_orig = img_bgr.shape[:2]

res_def = detector.predict(pil_def, mb, threshold=0.78)
print('\n=== 2. Defective Bottle (broken_large/000.png) ===')
print(f'  Anomaly score: {res_def["anomaly_score"]:.4f}')
print(f'  Prediction (thresh=0.78): {res_def["prediction"]}')

# CP2 localization pipeline matching notebook
amap, _ = get_anomaly_map_from_patch_scores(res_def['patch_scores'].numpy())
amap_resized = cv2.resize(amap, (w_orig, h_orig), interpolation=cv2.INTER_CUBIC)
amap_smooth = cv2.GaussianBlur(amap_resized, (7, 7), 0)
normalized = cv2.normalize(amap_smooth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
binary_mask = (normalized >= 180).astype(np.uint8) * 255
kernel = np.ones((5, 5), np.uint8)
binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

# Contours & boxes
contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
boxes = []
min_area = 150
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area >= min_area:
        boxes.append(cv2.boundingRect(cnt))

print(f'  Detected Bounding Boxes: {len(boxes)}')
for idx, (x, y, w, h) in enumerate(boxes):
    print(f'    Box #{idx+1}: x={x}, y={y}, w={w}, h={h}')

# Compare with Ground Truth
gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
gt_binary = gt_mask > 0
pred_binary = binary_mask > 0

intersection = np.logical_and(pred_binary, gt_binary).sum()
union = np.logical_or(pred_binary, gt_binary).sum()
iou = intersection / union if union > 0 else 1.0
dice = (2 * intersection) / (pred_binary.sum() + gt_binary.sum()) if (pred_binary.sum() + gt_binary.sum()) > 0 else 1.0

print(f'  Ground Truth Verification:')
print(f'    IoU:  {iou:.4f}')
print(f'    Dice: {dice:.4f}')
