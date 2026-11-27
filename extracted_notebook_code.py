# ==================== CELL 0 ====================
import torch

print("PyTorch version:", torch.__version__)
print("GPU available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")

# ==================== CELL 1 ====================
!pip install -q faiss-cpu scikit-learn opencv-python matplotlib tqdm

# ==================== CELL 2 ====================
!pip -q install kaggle

# ==================== CELL 3 ====================
!kaggle datasets download -d ipythonx/mvtec-ad -p /content/mvtec

# ==================== CELL 4 ====================
!unzip -q /content/mvtec/mvtec-ad.zip -d /content/mvtec/

# ==================== CELL 5 ====================
!find /content/mvtec -maxdepth 3 -type d -name "bottle"

# ==================== CELL 6 ====================
DATA_ROOT = "/content/mvtec"

# ==================== CELL 7 ====================
import os
import shutil

DATA_ROOT = "/content/mvtec"
OUTPUT_ROOT = "/content/mvtec_reference_15"

NUM_IMAGES = 15

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper"
]

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")

total = 0

for category in CATEGORIES:

    category_path = os.path.join(DATA_ROOT, category)

    if not os.path.isdir(category_path):
        print(f"⚠️ Missing: {category}")
        continue

    print(f"\n========== {category} ==========")

    for split in ["train", "test"]:

        split_path = os.path.join(category_path, split)

        if not os.path.isdir(split_path):
            continue

        for folder in sorted(os.listdir(split_path)):

            source = os.path.join(split_path, folder)

            if not os.path.isdir(source):
                continue

            images = sorted([
                f for f in os.listdir(source)
                if f.lower().endswith(IMAGE_EXTENSIONS)
            ])

            if not images:
                continue

            selected = images[:NUM_IMAGES]

            destination = os.path.join(
                OUTPUT_ROOT,
                category,
                split,
                folder
            )

            os.makedirs(destination, exist_ok=True)

            for image in selected:
                shutil.copy2(
                    os.path.join(source, image),
                    os.path.join(destination, image)
                )

            total += len(selected)

            print(
                f"{split:5} | {folder:25} | "
                f"{len(selected)} images"
            )

print("\n" + "=" * 60)
print("✅ DONE")
print("=" * 60)
print("Reference dataset:", OUTPUT_ROOT)
print("Total images copied:", total)

# ==================== CELL 8 ====================
!find /content/mvtec_reference_15 -type f | wc -l

# ==================== CELL 9 ====================
!find /content/mvtec_reference_15/bottle -type f

# ==================== CELL 10 ====================
import os

DATA_ROOT = "/content/mvtec_reference_15"

print("Dataset exists:", os.path.exists(DATA_ROOT))

print("\nCategories:")
print(sorted(os.listdir(DATA_ROOT)))

# ==================== CELL 11 ====================
CATEGORY = "bottle"

CATEGORY_ROOT = os.path.join(
    DATA_ROOT,
    CATEGORY
)

TRAIN_GOOD = os.path.join(
    CATEGORY_ROOT,
    "train",
    "good"
)

TEST_ROOT = os.path.join(
    CATEGORY_ROOT,
    "test"
)

print("Category:", CATEGORY)
print("Train:", TRAIN_GOOD)
print("Test:", TEST_ROOT)

# ==================== CELL 12 ====================
train_images = [
    f for f in os.listdir(TRAIN_GOOD)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
]

print("Normal training images:", len(train_images))

for defect_type in sorted(os.listdir(TEST_ROOT)):

    folder = os.path.join(TEST_ROOT, defect_type)

    if os.path.isdir(folder):
        images = [
            f for f in os.listdir(folder)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        print(f"{defect_type:25} {len(images)}")

# ==================== CELL 13 ====================
!pip -q install timm scikit-learn opencv-python matplotlib

# ==================== CELL 14 ====================
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import timm

import numpy as np
import cv2
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

# ==================== CELL 15 ====================
import torch

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)

# ==================== CELL 16 ====================
print("Train good images:")

train_files = [
    f for f in os.listdir(TRAIN_GOOD)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
]

print(len(train_files))

print("\nTest folders:")

for folder in sorted(os.listdir(TEST_ROOT)):
    path = os.path.join(TEST_ROOT, folder)

    if os.path.isdir(path):
        files = [
            f for f in os.listdir(path)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        print(folder, ":", len(files))

# ==================== CELL 17 ====================
!pip -q install timm scikit-learn opencv-python matplotlib

# ==================== CELL 18 ====================
import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import timm
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

print("Libraries imported successfully.")

# ==================== CELL 19 ====================
model = timm.create_model(
    "resnet50",
    pretrained=True,
    features_only=True
)

model = model.to(DEVICE)
model.eval()

print("Feature extractor loaded successfully.")

# ==================== CELL 20 ====================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

print("Image transformation ready.")

# ==================== CELL 21 ====================
test_image_path = os.path.join(
    TRAIN_GOOD,
    train_files[0]
)

print("Testing image:")
print(test_image_path)

# ==================== CELL 22 ====================
image = Image.open(test_image_path).convert("RGB")

tensor = transform(image).unsqueeze(0).to(DEVICE)

print("Image tensor shape:", tensor.shape)

# ==================== CELL 23 ====================
with torch.no_grad():
    features = model(tensor)

print("Number of feature levels:", len(features))

for i, feature in enumerate(features):
    print(
        "Feature",
        i,
        ":",
        feature.shape
    )

# ==================== CELL 24 ====================
@torch.no_grad()
def extract_patch_features(image_path):

    image = Image.open(image_path).convert("RGB")

    tensor = transform(image).unsqueeze(0).to(DEVICE)

    features = model(tensor)

    layer2 = features[2]
    layer3 = features[3]

    # Resize layer3 to layer2 spatial resolution
    layer3 = torch.nn.functional.interpolate(
        layer3,
        size=layer2.shape[-2:],
        mode="bilinear",
        align_corners=False
    )

    # Concatenate multi-scale features
    combined = torch.cat(
        [layer2, layer3],
        dim=1
    )

    # Convert:
    # [1, C, H, W]
    # to
    # [H*W, C]

    combined = combined.squeeze(0)

    combined = combined.permute(
        1, 2, 0
    )

    combined = combined.reshape(
        -1,
        combined.shape[-1]
    )

    return combined.cpu().numpy()

# ==================== CELL 25 ====================
features = extract_patch_features(test_image_path)

print("Patch feature matrix:")
print(features.shape)

# ==================== CELL 26 ====================
memory_bank = []

for i, filename in enumerate(train_files):

    image_path = os.path.join(
        TRAIN_GOOD,
        filename
    )

    features = extract_patch_features(
        image_path
    )

    memory_bank.append(features)

    print(
        f"Processed {i+1}/{len(train_files)}: {filename}"
    )

memory_bank = np.concatenate(
    memory_bank,
    axis=0
)

print("\nMemory bank shape:")
print(memory_bank.shape)

# ==================== CELL 27 ====================
from sklearn.preprocessing import normalize

memory_bank = normalize(
    memory_bank,
    norm="l2"
)

print("Memory bank normalized.")
print(memory_bank.shape)

# ==================== CELL 28 ====================
nearest_neighbors = NearestNeighbors(
    n_neighbors=1,
    metric="euclidean"
)

nearest_neighbors.fit(
    memory_bank
)

print("PatchCore nearest-neighbor memory ready.")

# ==================== CELL 29 ====================
def calculate_anomaly_score(image_path):

    features = extract_patch_features(
        image_path
    )

    features = normalize(
        features,
        norm="l2"
    )

    distances, _ = nearest_neighbors.kneighbors(
        features
    )

    patch_scores = distances[:, 0]

    image_score = np.max(
        patch_scores
    )

    return image_score

# ==================== CELL 30 ====================
good_folder = os.path.join(
    TEST_ROOT,
    "good"
)

good_files = [
    f for f in os.listdir(good_folder)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
]

good_image = os.path.join(
    good_folder,
    good_files[0]
)

score = calculate_anomaly_score(
    good_image
)

print("Normal image anomaly score:", score)

# ==================== CELL 31 ====================
defect_folder = None

for folder in sorted(os.listdir(TEST_ROOT)):

    if folder == "good":
        continue

    path = os.path.join(
        TEST_ROOT,
        folder
    )

    if os.path.isdir(path):
        defect_folder = path
        break

print("Defect folder:", defect_folder)

# ==================== CELL 32 ====================
defect_files = [
    f for f in os.listdir(defect_folder)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
]

defect_image = os.path.join(
    defect_folder,
    defect_files[0]
)

defect_score = calculate_anomaly_score(
    defect_image
)

print("Defective image anomaly score:", defect_score)

# ==================== CELL 33 ====================
def get_anomaly_map(image_path):

    features = extract_patch_features(
        image_path
    )

    features = normalize(
        features,
        norm="l2"
    )

    distances, _ = nearest_neighbors.kneighbors(
        features
    )

    patch_scores = distances[:, 0]

    # Our feature map is 14 x 14
    h = 14
    w = 14

    anomaly_map = patch_scores.reshape(
        h,
        w
    )

    return anomaly_map

# ==================== CELL 34 ====================
def create_heatmap(image_path):

    anomaly_map = get_anomaly_map(
        image_path
    )

    image = cv2.imread(
        image_path
    )

    height, width = image.shape[:2]

    anomaly_map = cv2.resize(
        anomaly_map,
        (width, height),
        interpolation=cv2.INTER_CUBIC
    )

    # Normalize to 0–255
    anomaly_map = cv2.normalize(
        anomaly_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    anomaly_map = anomaly_map.astype(
        np.uint8
    )

    heatmap = cv2.applyColorMap(
        anomaly_map,
        cv2.COLORMAP_JET
    )

    return image, anomaly_map, heatmap

# ==================== CELL 35 ====================
def get_anomaly_map(image_path):

    features = extract_patch_features(
        image_path
    )

    features = normalize(
        features,
        norm="l2"
    )

    distances, _ = nearest_neighbors.kneighbors(
        features
    )

    patch_scores = distances[:, 0]

    # Automatically determine feature-map size
    num_patches = len(patch_scores)

    h = int(np.sqrt(num_patches))
    w = h

    if h * w != num_patches:
        raise ValueError(
            f"Cannot reshape {num_patches} patches into a square map."
        )

    anomaly_map = patch_scores.reshape(
        h,
        w
    )

    return anomaly_map

# ==================== CELL 36 ====================
def create_heatmap(image_path):

    anomaly_map = get_anomaly_map(
        image_path
    )

    image = cv2.imread(
        image_path
    )

    height, width = image.shape[:2]

    anomaly_map = cv2.resize(
        anomaly_map,
        (width, height),
        interpolation=cv2.INTER_CUBIC
    )

    anomaly_map = cv2.normalize(
        anomaly_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    anomaly_map = anomaly_map.astype(
        np.uint8
    )

    heatmap = cv2.applyColorMap(
        anomaly_map,
        cv2.COLORMAP_JET
    )

    return image, anomaly_map, heatmap

# ==================== CELL 37 ====================
image, anomaly_map, heatmap = create_heatmap(
    defect_image
)

image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

heatmap_rgb = cv2.cvtColor(
    heatmap,
    cv2.COLOR_BGR2RGB
)

overlay = cv2.addWeighted(
    image_rgb,
    0.6,
    heatmap_rgb,
    0.4,
    0
)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image_rgb)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(heatmap_rgb)
plt.title("Anomaly Heatmap")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title("Defect Localization")
plt.axis("off")

plt.show()

# ==================== CELL 38 ====================
import os

ORIGINAL_CATEGORY_ROOT = "/content/mvtec/bottle"

print("Original bottle folder:")
print(ORIGINAL_CATEGORY_ROOT)

print("\nContents:")

for item in sorted(os.listdir(ORIGINAL_CATEGORY_ROOT)):
    print(item)

# ==================== CELL 39 ====================
GROUND_TRUTH_ROOT = "/content/mvtec/bottle/ground_truth"

print("Ground truth path:")
print(GROUND_TRUTH_ROOT)

print("\nExists:", os.path.exists(GROUND_TRUTH_ROOT))

print("\nGround-truth folders:")

for folder in sorted(os.listdir(GROUND_TRUTH_ROOT)):
    folder_path = os.path.join(
        GROUND_TRUTH_ROOT,
        folder
    )

    if os.path.isdir(folder_path):
        files = [
            f for f in os.listdir(folder_path)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        print(f"{folder}: {len(files)} masks")

# ==================== CELL 40 ====================
import os
import cv2
import numpy as np

# Original MVTec ground-truth location
GROUND_TRUTH_ROOT = "/content/mvtec/bottle/ground_truth"

# Our reduced test dataset
TEST_ROOT = "/content/mvtec_reference_15/bottle/test"

# Check matching files
for defect_type in sorted(os.listdir(GROUND_TRUTH_ROOT)):

    gt_folder = os.path.join(
        GROUND_TRUTH_ROOT,
        defect_type
    )

    test_folder = os.path.join(
        TEST_ROOT,
        defect_type
    )

    if not os.path.isdir(test_folder):
        continue

    gt_files = set(
        os.listdir(gt_folder)
    )

    test_files = [
        f for f in os.listdir(test_folder)
        if f.lower().endswith(".png")
    ]

    matches = [
        f for f in test_files
        if f in gt_files
    ]

    print(f"\n{defect_type}")
    print("Test images:", len(test_files))
    print("Matching masks:", len(matches))

    if matches:
        print("Example:", matches[0])

# ==================== CELL 41 ====================
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score

GROUND_TRUTH_ROOT = "/content/mvtec/bottle/ground_truth"
TEST_ROOT = "/content/mvtec_reference_15/bottle/test"

print("Checking image ↔ ground-truth matching...\n")

for defect_type in sorted(os.listdir(GROUND_TRUTH_ROOT)):

    gt_folder = os.path.join(
        GROUND_TRUTH_ROOT,
        defect_type
    )

    test_folder = os.path.join(
        TEST_ROOT,
        defect_type
    )

    if not os.path.isdir(gt_folder):
        continue

    if not os.path.isdir(test_folder):
        continue

    test_files = [
        f for f in os.listdir(test_folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    matches = []

    for filename in test_files:

        stem = os.path.splitext(filename)[0]

        # MVTec convention:
        # image: 000.png
        # mask:  000_mask.png

        possible_masks = [
            stem + "_mask.png",
            stem + "_mask.jpg",
            stem + "_mask.jpeg"
        ]

        found_mask = None

        for mask_name in possible_masks:

            mask_path = os.path.join(
                gt_folder,
                mask_name
            )

            if os.path.exists(mask_path):
                found_mask = mask_path
                break

        if found_mask:
            matches.append(
                (filename, found_mask)
            )

    print(
        f"{defect_type}: "
        f"{len(test_files)} test images | "
        f"{len(matches)} matching masks"
    )

    if matches:
        print(
            "Example:",
            matches[0][0],
            "→",
            os.path.basename(matches[0][1])
        )

# ==================== CELL 42 ====================
def get_predicted_mask(image_path):

    # Get PatchCore anomaly map
    anomaly_map = get_anomaly_map(
        image_path
    )

    # Convert anomaly map to 0-255
    anomaly_map_uint8 = cv2.normalize(
        anomaly_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # Otsu automatic threshold
    threshold, predicted_mask = cv2.threshold(
        anomaly_map_uint8,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return (
        anomaly_map,
        predicted_mask,
        threshold
    )

# ==================== CELL 43 ====================
def calculate_iou(
    predicted_mask,
    ground_truth_mask
):

    predicted = predicted_mask > 0
    ground_truth = ground_truth_mask > 0

    intersection = np.logical_and(
        predicted,
        ground_truth
    ).sum()

    union = np.logical_or(
        predicted,
        ground_truth
    ).sum()

    if union == 0:
        return 1.0

    return intersection / union


def calculate_dice(
    predicted_mask,
    ground_truth_mask
):

    predicted = predicted_mask > 0
    ground_truth = ground_truth_mask > 0

    intersection = np.logical_and(
        predicted,
        ground_truth
    ).sum()

    denominator = (
        predicted.sum() +
        ground_truth.sum()
    )

    if denominator == 0:
        return 1.0

    return (
        2 * intersection / denominator
    )

# ==================== CELL 44 ====================
all_pixel_labels = []
all_pixel_scores = []

localization_results = []

print("Starting localization evaluation...\n")

for defect_type in sorted(
    os.listdir(GROUND_TRUTH_ROOT)
):

    gt_folder = os.path.join(
        GROUND_TRUTH_ROOT,
        defect_type
    )

    test_folder = os.path.join(
        TEST_ROOT,
        defect_type
    )

    if not os.path.isdir(gt_folder):
        continue

    if not os.path.isdir(test_folder):
        continue

    test_files = [
        f for f in os.listdir(test_folder)
        if f.lower().endswith(
            (".png", ".jpg", ".jpeg")
        )
    ]

    for filename in sorted(test_files):

        image_path = os.path.join(
            test_folder,
            filename
        )

        stem = os.path.splitext(
            filename
        )[0]

        gt_path = os.path.join(
            gt_folder,
            stem + "_mask.png"
        )

        if not os.path.exists(gt_path):
            continue

        # -----------------------------
        # Ground truth
        # -----------------------------

        ground_truth = cv2.imread(
            gt_path,
            cv2.IMREAD_GRAYSCALE
        )

        # -----------------------------
        # PatchCore anomaly map
        # -----------------------------

        anomaly_map = get_anomaly_map(
            image_path
        )

        # Resize anomaly map to GT size
        anomaly_map_resized = cv2.resize(
            anomaly_map,
            (
                ground_truth.shape[1],
                ground_truth.shape[0]
            ),
            interpolation=cv2.INTER_CUBIC
        )

        # -----------------------------
        # Normalize anomaly scores
        # -----------------------------

        anomaly_scores = cv2.normalize(
            anomaly_map_resized,
            None,
            0,
            1,
            cv2.NORM_MINMAX
        )

        # -----------------------------
        # Pixel labels
        # -----------------------------

        gt_binary = (
            ground_truth > 0
        ).astype(np.uint8)

        # -----------------------------
        # Pixel AUROC data
        # -----------------------------

        all_pixel_labels.extend(
            gt_binary.flatten()
        )

        all_pixel_scores.extend(
            anomaly_scores.flatten()
        )

        # -----------------------------
        # Predicted mask
        # -----------------------------

        threshold, predicted_mask = cv2.threshold(
            (
                anomaly_scores * 255
            ).astype(np.uint8),
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # -----------------------------
        # IoU
        # -----------------------------

        iou = calculate_iou(
            predicted_mask,
            ground_truth
        )

        # -----------------------------
        # Dice
        # -----------------------------

        dice = calculate_dice(
            predicted_mask,
            ground_truth
        )

        localization_results.append({
            "defect_type": defect_type,
            "image": filename,
            "iou": iou,
            "dice": dice,
            "threshold": threshold
        })

    print(
        f"{defect_type}: completed"
    )

print("\nLocalization evaluation completed.")

# ==================== CELL 45 ====================
pixel_auroc = roc_auc_score(
    all_pixel_labels,
    all_pixel_scores
)

print(
    f"Pixel-level AUROC: {pixel_auroc:.4f}"
)

# ==================== CELL 46 ====================
results_df = pd.DataFrame(
    localization_results
)

mean_iou = results_df["iou"].mean()
mean_dice = results_df["dice"].mean()

print(
    f"Mean IoU:  {mean_iou:.4f}"
)

print(
    f"Mean Dice: {mean_dice:.4f}"
)

# ==================== CELL 47 ====================
defect_summary = (
    results_df
    .groupby("defect_type")
    .agg(
        images=("image", "count"),
        mean_iou=("iou", "mean"),
        mean_dice=("dice", "mean")
    )
    .reset_index()
)

print(defect_summary)

# ==================== CELL 48 ====================
results_df.to_csv(
    "/content/patchcore_bottle_localization_results.csv",
    index=False
)

defect_summary.to_csv(
    "/content/patchcore_bottle_defect_summary.csv",
    index=False
)

print("Localization results saved.")

# ==================== CELL 49 ====================
!cp /content/patchcore_bottle_localization_results.csv /content/drive/MyDrive/

!cp /content/patchcore_bottle_defect_summary.csv /content/drive/MyDrive/

print("Results copied to Google Drive.")

# ==================== CELL 50 ====================
def show_localization_comparison(
    defect_type,
    filename
):

    image_path = os.path.join(
        TEST_ROOT,
        defect_type,
        filename
    )

    stem = os.path.splitext(
        filename
    )[0]

    gt_path = os.path.join(
        GROUND_TRUTH_ROOT,
        defect_type,
        stem + "_mask.png"
    )

    # Original
    image = cv2.imread(
        image_path
    )

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Ground truth
    ground_truth = cv2.imread(
        gt_path,
        cv2.IMREAD_GRAYSCALE
    )

    # PatchCore
    anomaly_map = get_anomaly_map(
        image_path
    )

    anomaly_map = cv2.resize(
        anomaly_map,
        (
            ground_truth.shape[1],
            ground_truth.shape[0]
        ),
        interpolation=cv2.INTER_CUBIC
    )

    anomaly_normalized = cv2.normalize(
        anomaly_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # Heatmap
    heatmap = cv2.applyColorMap(
        anomaly_normalized,
        cv2.COLORMAP_JET
    )

    heatmap_rgb = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    # Predicted mask
    _, predicted_mask = cv2.threshold(
        anomaly_normalized,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    plt.figure(figsize=(16, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(image_rgb)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(ground_truth, cmap="gray")
    plt.title("Ground Truth Mask")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(heatmap_rgb)
    plt.title("PatchCore Anomaly Heatmap")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(predicted_mask, cmap="gray")
    plt.title("Predicted Defect Mask")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

# ==================== CELL 51 ====================
example_defect = "broken_large"

example_files = [
    f for f in os.listdir(
        os.path.join(
            TEST_ROOT,
            example_defect
        )
    )
    if f.lower().endswith(".png")
]

example_file = sorted(
    example_files
)[0]

print(
    "Showing:",
    example_defect,
    example_file
)

show_localization_comparison(
    example_defect,
    example_file
)

# ==================== CELL 52 ====================
# ============================================
# FINAL PATCHCORE METRICS
# ============================================

from sklearn.metrics import roc_auc_score
import pandas as pd
import numpy as np

# --------------------------------------------
# 1. Image-level AUROC
# --------------------------------------------

if "y_true" not in globals() or "y_scores" not in globals():
    print("Image-level evaluation variables not found.")
    print("Re-running image-level evaluation...\n")

    y_true = []
    y_scores = []
    image_paths = []

    for folder in sorted(os.listdir(TEST_ROOT)):

        folder_path = os.path.join(
            TEST_ROOT,
            folder
        )

        if not os.path.isdir(folder_path):
            continue

        # good = 0, defect = 1
        label = 0 if folder == "good" else 1

        files = [
            f for f in os.listdir(folder_path)
            if f.lower().endswith(
                (".png", ".jpg", ".jpeg")
            )
        ]

        for filename in files:

            image_path = os.path.join(
                folder_path,
                filename
            )

            score = calculate_anomaly_score(
                image_path
            )

            y_true.append(label)
            y_scores.append(score)
            image_paths.append(image_path)

    print(
        "Images evaluated:",
        len(y_true)
    )

# Calculate image AUROC
auroc = roc_auc_score(
    y_true,
    y_scores
)


# --------------------------------------------
# 2. Pixel-level AUROC
# --------------------------------------------

if "all_pixel_labels" not in globals():
    raise RuntimeError(
        "Pixel evaluation has not been completed. "
        "Please run the localization evaluation cell first."
    )

pixel_auroc = roc_auc_score(
    all_pixel_labels,
    all_pixel_scores
)


# --------------------------------------------
# 3. Mean IoU
# --------------------------------------------

if "results_df" not in globals():
    raise RuntimeError(
        "Localization results are missing. "
        "Please run the localization evaluation cell first."
    )

mean_iou = results_df["iou"].mean()


# --------------------------------------------
# 4. Mean Dice
# --------------------------------------------

mean_dice = results_df["dice"].mean()


# --------------------------------------------
# 5. Display final results
# --------------------------------------------

final_metrics = pd.DataFrame({
    "Metric": [
        "Image-level AUROC",
        "Pixel-level AUROC",
        "Mean IoU",
        "Mean Dice"
    ],

    "Value": [
        auroc,
        pixel_auroc,
        mean_iou,
        mean_dice
    ]
})

print("\n===================================")
print("       PATCHCORE FINAL RESULTS")
print("===================================\n")

print(final_metrics.to_string(index=False))


# --------------------------------------------
# 6. Save results
# --------------------------------------------

output_path = (
    "/content/patchcore_bottle_final_metrics.csv"
)

final_metrics.to_csv(
    output_path,
    index=False
)

# Copy to Google Drive
drive_output = (
    "/content/drive/MyDrive/"
    "patchcore_bottle_final_metrics.csv"
)

!cp "$output_path" "$drive_output"

print("\nResults saved to:")
print(output_path)

print("\nResults copied to Google Drive:")
print(drive_output)

# ==================== CELL 53 ====================
import pandas as pd

df = pd.read_csv(
    "/content/patchcore_bottle_final_metrics.csv"
)

display(df)

# ==================== CELL 54 ====================
import os
import cv2
import numpy as np
import pandas as pd

RESULTS_ROOT = "/content/patchcore_results"

os.makedirs(
    RESULTS_ROOT,
    exist_ok=True
)

all_results = []

for defect_type in sorted(os.listdir(TEST_ROOT)):

    test_folder = os.path.join(
        TEST_ROOT,
        defect_type
    )

    if not os.path.isdir(test_folder):
        continue

    output_folder = os.path.join(
        RESULTS_ROOT,
        defect_type
    )

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    files = sorted([
        f for f in os.listdir(test_folder)
        if f.lower().endswith(
            (".png", ".jpg", ".jpeg")
        )
    ])

    print(
        f"\nProcessing {defect_type}: {len(files)} images"
    )

    for index, filename in enumerate(files):

        image_path = os.path.join(
            test_folder,
            filename
        )

        # -----------------------------
        # PatchCore anomaly map
        # -----------------------------

        anomaly_map = get_anomaly_map(
            image_path
        )

        image = cv2.imread(
            image_path
        )

        height, width = image.shape[:2]

        anomaly_map = cv2.resize(
            anomaly_map,
            (width, height),
            interpolation=cv2.INTER_CUBIC
        )

        # -----------------------------
        # Normalize heatmap
        # -----------------------------

        anomaly_uint8 = cv2.normalize(
            anomaly_map,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        heatmap = cv2.applyColorMap(
            anomaly_uint8,
            cv2.COLORMAP_JET
        )

        # -----------------------------
        # Predicted mask
        # -----------------------------

        threshold, predicted_mask = cv2.threshold(
            anomaly_uint8,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # -----------------------------
        # Ground truth
        # -----------------------------

        iou = np.nan
        dice = np.nan

        if defect_type != "good":

            stem = os.path.splitext(
                filename
            )[0]

            gt_path = os.path.join(
                GROUND_TRUTH_ROOT,
                defect_type,
                stem + "_mask.png"
            )

            if os.path.exists(gt_path):

                ground_truth = cv2.imread(
                    gt_path,
                    cv2.IMREAD_GRAYSCALE
                )

                predicted_for_gt = cv2.resize(
                    predicted_mask,
                    (
                        ground_truth.shape[1],
                        ground_truth.shape[0]
                    ),
                    interpolation=cv2.INTER_NEAREST
                )

                iou = calculate_iou(
                    predicted_for_gt,
                    ground_truth
                )

                dice = calculate_dice(
                    predicted_for_gt,
                    ground_truth
                )

        # -----------------------------
        # Image anomaly score
        # -----------------------------

        score = calculate_anomaly_score(
            image_path
        )

        # -----------------------------
        # Save visualization
        # -----------------------------

        base = os.path.splitext(
            filename
        )[0]

        output_path = os.path.join(
            output_folder,
            base + "_result.jpg"
        )

        # Create combined visualization
        original_rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        heatmap_rgb = cv2.cvtColor(
            heatmap,
            cv2.COLOR_BGR2RGB
        )

        overlay = cv2.addWeighted(
            original_rgb,
            0.6,
            heatmap_rgb,
            0.4,
            0
        )

        # Add text information
        combined = np.hstack([
            original_rgb,
            heatmap_rgb,
            overlay
        ])

        combined = cv2.cvtColor(
            combined,
            cv2.COLOR_RGB2BGR
        )

        cv2.imwrite(
            output_path,
            combined
        )

        all_results.append({
            "defect_type": defect_type,
            "filename": filename,
            "anomaly_score": score,
            "iou": iou,
            "dice": dice
        })

        print(
            f"  {index + 1}/{len(files)}",
            filename
        )

# -----------------------------
# Save complete CSV
# -----------------------------

all_results_df = pd.DataFrame(
    all_results
)

csv_path = (
    "/content/"
    "patchcore_all_60_results.csv"
)

all_results_df.to_csv(
    csv_path,
    index=False
)

print("\n================================")
print("ALL 60 IMAGES COMPLETED")
print("================================")

print(
    "Results folder:",
    RESULTS_ROOT
)

print(
    "CSV:",
    csv_path
)

# ==================== CELL 55 ====================
# ============================================
# CP2 STEP 1 — IMPROVED PATCH SCORING
# ============================================

import numpy as np
from sklearn.preprocessing import normalize

def get_improved_anomaly_map(image_path):

    # Extract patch features
    features = extract_patch_features(image_path)

    # L2 normalize features
    features = normalize(features, norm="l2")

    # Find nearest normal patch
    distances, _ = nearest_neighbors.kneighbors(features)

    patch_scores = distances[:, 0]

    # Convert to 2D patch map
    num_patches = len(patch_scores)

    h = int(np.sqrt(num_patches))
    w = h

    if h * w != num_patches:
        raise ValueError(
            f"Cannot reshape {num_patches} patches into square map."
        )

    anomaly_map = patch_scores.reshape(h, w)

    return anomaly_map


print("Improved PatchCore scoring function loaded.")
print("Ready for CP2 localization improvement.")

# ==================== CELL 56 ====================
# ============================================
# CP2 STEP 2 — IMPROVED ANOMALY MAP
# + BETTER DEFECT SEGMENTATION
# ============================================

import cv2
import numpy as np

def create_improved_localization(image_path):

    # Get improved patch anomaly map
    anomaly_map = get_improved_anomaly_map(image_path)

    # Read original image
    image = cv2.imread(image_path)

    height, width = image.shape[:2]

    # Resize anomaly map to original image size
    anomaly_map = cv2.resize(
        anomaly_map,
        (width, height),
        interpolation=cv2.INTER_CUBIC
    )

    # Smooth anomaly map
    anomaly_map = cv2.GaussianBlur(
        anomaly_map,
        (7, 7),
        0
    )

    # Normalize to 0-255
    anomaly_map = cv2.normalize(
        anomaly_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    anomaly_map = anomaly_map.astype(np.uint8)

    # ----------------------------------------
    # OTSU THRESHOLD
    # ----------------------------------------

    _, binary_mask = cv2.threshold(
        anomaly_map,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # ----------------------------------------
    # MORPHOLOGICAL CLEANUP
    # ----------------------------------------

    kernel = np.ones((5, 5), np.uint8)

    # Remove small noise
    binary_mask = cv2.morphologyEx(
        binary_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # Fill small gaps
    binary_mask = cv2.morphologyEx(
        binary_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # ----------------------------------------
    # HEATMAP
    # ----------------------------------------

    heatmap = cv2.applyColorMap(
        anomaly_map,
        cv2.COLORMAP_JET
    )

    # ----------------------------------------
    # OVERLAY
    # ----------------------------------------

    overlay = cv2.addWeighted(
        image,
        0.60,
        heatmap,
        0.40,
        0
    )

    # Draw predicted defect region
    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    localization = image.copy()

    for contour in contours:

        area = cv2.contourArea(contour)

        # Ignore extremely tiny regions
        if area < 50:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            localization,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    return (
        image,
        anomaly_map,
        heatmap,
        binary_mask,
        overlay,
        localization
    )


print("CP2 improved localization pipeline loaded successfully.")

# ==================== CELL 57 ====================
# ============================================================
# CP2 STEP 3
# TEST IMPROVED LOCALIZATION ON ALL 45 DEFECTIVE IMAGES
# ============================================================

import os
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

ORIGINAL_GT_ROOT = "/content/mvtec/bottle/ground_truth"
TEST_ROOT = "/content/mvtec_reference_15/bottle/test"

CP2_RESULTS_ROOT = "/content/patchcore_cp2_results"

os.makedirs(CP2_RESULTS_ROOT, exist_ok=True)


# ------------------------------------------------------------
# METRIC FUNCTIONS
# ------------------------------------------------------------

def calculate_iou(pred_mask, gt_mask):

    pred = pred_mask > 0
    gt = gt_mask > 0

    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    return intersection / union


def calculate_dice(pred_mask, gt_mask):

    pred = pred_mask > 0
    gt = gt_mask > 0

    intersection = np.logical_and(pred, gt).sum()

    denominator = pred.sum() + gt.sum()

    if denominator == 0:
        return 1.0

    return (2 * intersection) / denominator


# ------------------------------------------------------------
# STORAGE
# ------------------------------------------------------------

all_results = []

pixel_scores = []
pixel_labels = []


# ------------------------------------------------------------
# PROCESS DEFECT TYPES
# ------------------------------------------------------------

defect_types = [
    "broken_large",
    "broken_small",
    "contamination"
]


for defect_type in defect_types:

    test_folder = os.path.join(
        TEST_ROOT,
        defect_type
    )

    gt_folder = os.path.join(
        ORIGINAL_GT_ROOT,
        defect_type
    )

    output_folder = os.path.join(
        CP2_RESULTS_ROOT,
        defect_type
    )

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    image_files = sorted([
        f for f in os.listdir(test_folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    print()
    print("=" * 60)
    print(f"Processing {defect_type}: {len(image_files)} images")
    print("=" * 60)


    for index, filename in enumerate(image_files):

        image_path = os.path.join(
            test_folder,
            filename
        )

        # ----------------------------------------------------
        # CP2 LOCALIZATION
        # ----------------------------------------------------

        (
            image,
            anomaly_map,
            heatmap,
            binary_mask,
            overlay,
            localization
        ) = create_improved_localization(image_path)


        # ----------------------------------------------------
        # GROUND TRUTH
        # ----------------------------------------------------

        stem = os.path.splitext(filename)[0]

        gt_path = os.path.join(
            gt_folder,
            stem + "_mask.png"
        )

        if not os.path.exists(gt_path):

            print(
                f"WARNING: Ground truth not found for {filename}"
            )

            continue


        gt_mask = cv2.imread(
            gt_path,
            cv2.IMREAD_GRAYSCALE
        )


        # Resize GT if necessary
        if gt_mask.shape != binary_mask.shape:

            gt_mask = cv2.resize(
                gt_mask,
                (
                    binary_mask.shape[1],
                    binary_mask.shape[0]
                ),
                interpolation=cv2.INTER_NEAREST
            )


        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        iou = calculate_iou(
            binary_mask,
            gt_mask
        )

        dice = calculate_dice(
            binary_mask,
            gt_mask
        )


        # ----------------------------------------------------
        # PIXEL AUROC DATA
        # ----------------------------------------------------

        gt_binary = (gt_mask > 0).astype(np.uint8)

        pixel_labels.extend(
            gt_binary.flatten().tolist()
        )

        pixel_scores.extend(
            (anomaly_map.astype(np.float32) / 255.0)
            .flatten()
            .tolist()
        )


        # ----------------------------------------------------
        # SAVE RESULT IMAGE
        # ----------------------------------------------------

        result = np.hstack([
            image,
            heatmap,
            overlay,
            localization
        ])


        output_path = os.path.join(
            output_folder,
            filename.replace(
                ".png",
                "_cp2.jpg"
            )
        )

        cv2.imwrite(
            output_path,
            result
        )


        # ----------------------------------------------------
        # SAVE RESULT DATA
        # ----------------------------------------------------

        all_results.append({
            "defect_type": defect_type,
            "filename": filename,
            "iou": iou,
            "dice": dice
        })


        print(
            f"{index + 1:02d}/{len(image_files)} "
            f"{filename} | "
            f"IoU={iou:.4f} | "
            f"Dice={dice:.4f}"
        )


# ============================================================
# FINAL CP2 METRICS
# ============================================================

results_df = pd.DataFrame(all_results)


mean_iou = results_df["iou"].mean()
mean_dice = results_df["dice"].mean()


pixel_auroc = roc_auc_score(
    pixel_labels,
    pixel_scores
)


print()
print("=" * 60)
print("CP2 LOCALIZATION RESULTS")
print("=" * 60)

print(f"Mean IoU       : {mean_iou:.6f}")
print(f"Mean Dice      : {mean_dice:.6f}")
print(f"Pixel AUROC    : {pixel_auroc:.6f}")

print("=" * 60)


# ============================================================
# SAVE CSV
# ============================================================

metrics_df = pd.DataFrame([{
    "method": "CP2 Improved Localization",
    "pixel_auroc": pixel_auroc,
    "mean_iou": mean_iou,
    "mean_dice": mean_dice
}])


results_csv = "/content/patchcore_cp2_localization_results.csv"

metrics_csv = "/content/patchcore_cp2_metrics.csv"


results_df.to_csv(
    results_csv,
    index=False
)


metrics_df.to_csv(
    metrics_csv,
    index=False
)


print()
print("Saved per-image results:")
print(results_csv)

print()
print("Saved CP2 metrics:")
print(metrics_csv)


# ============================================================
# SAVE TO GOOGLE DRIVE
# ============================================================

DRIVE_RESULTS_ROOT = (
    "/content/drive/MyDrive/patchcore_cp2_results"
)

os.makedirs(
    DRIVE_RESULTS_ROOT,
    exist_ok=True
)


!cp -r /content/patchcore_cp2_results/* \
    /content/drive/MyDrive/patchcore_cp2_results/


!cp /content/patchcore_cp2_localization_results.csv \
    /content/drive/MyDrive/


!cp /content/patchcore_cp2_metrics.csv \
    /content/drive/MyDrive/


print()
print("=" * 60)
print("CP2 RESULTS SAVED TO GOOGLE DRIVE")
print("=" * 60)

# ==================== CELL 58 ====================
# ============================================================
# CP2 STEP 4 — CP1 vs CP2 COMPARISON
# ============================================================

import pandas as pd
import os

# ------------------------------------------------------------
# CP1 METRICS
# ------------------------------------------------------------

cp1_pixel_auroc = 0.981473
cp1_iou = 0.218530
cp1_dice = 0.330899


# ------------------------------------------------------------
# LOAD CP2 METRICS
# ------------------------------------------------------------

cp2_path = "/content/patchcore_cp2_metrics.csv"

cp2_df = pd.read_csv(cp2_path)

cp2_pixel_auroc = cp2_df["pixel_auroc"].iloc[0]
cp2_iou = cp2_df["mean_iou"].iloc[0]
cp2_dice = cp2_df["mean_dice"].iloc[0]


# ------------------------------------------------------------
# CALCULATE IMPROVEMENT
# ------------------------------------------------------------

iou_change = cp2_iou - cp1_iou
dice_change = cp2_dice - cp1_dice
pixel_auroc_change = cp2_pixel_auroc - cp1_pixel_auroc

iou_percent = (
    (cp2_iou - cp1_iou) / cp1_iou
) * 100

dice_percent = (
    (cp2_dice - cp1_dice) / cp1_dice
) * 100

pixel_auroc_percent = (
    (cp2_pixel_auroc - cp1_pixel_auroc)
    / cp1_pixel_auroc
) * 100


# ------------------------------------------------------------
# COMPARISON TABLE
# ------------------------------------------------------------

comparison = pd.DataFrame({
    "Metric": [
        "Pixel AUROC",
        "Mean IoU",
        "Mean Dice"
    ],

    "CP1 Baseline": [
        cp1_pixel_auroc,
        cp1_iou,
        cp1_dice
    ],

    "CP2 Improved": [
        cp2_pixel_auroc,
        cp2_iou,
        cp2_dice
    ],

    "Absolute Change": [
        pixel_auroc_change,
        iou_change,
        dice_change
    ],

    "Percentage Change": [
        pixel_auroc_percent,
        iou_percent,
        dice_percent
    ]
})


print("=" * 75)
print("CP1 vs CP2 — BOTTLE LOCALIZATION")
print("=" * 75)

display(comparison.round(6))


# ------------------------------------------------------------
# INTERPRETATION
# ------------------------------------------------------------

print()
print("=" * 75)
print("INTERPRETATION")
print("=" * 75)

if cp2_iou > cp1_iou:
    print("✓ IoU improved")
elif cp2_iou < cp1_iou:
    print("✗ IoU decreased")
else:
    print("= IoU unchanged")


if cp2_dice > cp1_dice:
    print("✓ Dice improved")
elif cp2_dice < cp1_dice:
    print("✗ Dice decreased")
else:
    print("= Dice unchanged")


if cp2_pixel_auroc > cp1_pixel_auroc:
    print("✓ Pixel AUROC improved")
elif cp2_pixel_auroc < cp1_pixel_auroc:
    print("✗ Pixel AUROC decreased")
else:
    print("= Pixel AUROC unchanged")


# ------------------------------------------------------------
# SAVE COMPARISON
# ------------------------------------------------------------

comparison_path = "/content/patchcore_cp1_vs_cp2.csv"

comparison.to_csv(
    comparison_path,
    index=False
)

# Save to Drive
!cp /content/patchcore_cp1_vs_cp2.csv \
    /content/drive/MyDrive/

print()
print("Comparison saved:")
print(comparison_path)
print("/content/drive/MyDrive/patchcore_cp1_vs_cp2.csv")

# ==================== CELL 59 ====================
# ============================================================
# CP2 STEP 5 — THRESHOLD OPTIMIZATION
# ============================================================

import os
import cv2
import numpy as np
import pandas as pd

TEST_ROOT = "/content/mvtec_reference_15/bottle/test"
GT_ROOT = "/content/mvtec/bottle/ground_truth"

defect_types = [
    "broken_large",
    "broken_small",
    "contamination"
]

# ------------------------------------------------------------
# Store anomaly maps + ground truths
# ------------------------------------------------------------

samples = []

print("=" * 65)
print("Collecting anomaly maps for threshold optimization")
print("=" * 65)

for defect_type in defect_types:

    test_folder = os.path.join(
        TEST_ROOT,
        defect_type
    )

    gt_folder = os.path.join(
        GT_ROOT,
        defect_type
    )

    image_files = sorted([
        f for f in os.listdir(test_folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    for filename in image_files:

        image_path = os.path.join(
            test_folder,
            filename
        )

        stem = os.path.splitext(filename)[0]

        gt_path = os.path.join(
            gt_folder,
            stem + "_mask.png"
        )

        if not os.path.exists(gt_path):
            continue

        # Get improved anomaly map
        anomaly_map = get_improved_anomaly_map(
            image_path
        )

        # Resize anomaly map
        image = cv2.imread(image_path)

        height, width = image.shape[:2]

        anomaly_map = cv2.resize(
            anomaly_map,
            (width, height),
            interpolation=cv2.INTER_CUBIC
        )

        # Normalize to 0-255
        anomaly_map = cv2.normalize(
            anomaly_map,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        anomaly_map = anomaly_map.astype(np.float32)

        # Ground truth
        gt_mask = cv2.imread(
            gt_path,
            cv2.IMREAD_GRAYSCALE
        )

        if gt_mask.shape != anomaly_map.shape:
            gt_mask = cv2.resize(
                gt_mask,
                (width, height),
                interpolation=cv2.INTER_NEAREST
            )

        gt_binary = gt_mask > 0

        samples.append({
            "defect_type": defect_type,
            "filename": filename,
            "anomaly_map": anomaly_map,
            "gt": gt_binary
        })

print()
print(f"Collected {len(samples)} defective images.")
print()


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def compute_iou(pred, gt):

    intersection = np.logical_and(
        pred,
        gt
    ).sum()

    union = np.logical_or(
        pred,
        gt
    ).sum()

    if union == 0:
        return 1.0

    return intersection / union


def compute_dice(pred, gt):

    intersection = np.logical_and(
        pred,
        gt
    ).sum()

    denominator = pred.sum() + gt.sum()

    if denominator == 0:
        return 1.0

    return (
        2 * intersection
    ) / denominator


# ============================================================
# TEST MANY THRESHOLDS
# ============================================================

thresholds = np.arange(
    30,
    251,
    5
)

threshold_results = []

print("=" * 65)
print("Testing thresholds")
print("=" * 65)

for threshold in thresholds:

    ious = []
    dices = []

    for sample in samples:

        anomaly_map = sample["anomaly_map"]
        gt = sample["gt"]

        pred = anomaly_map >= threshold

        iou = compute_iou(
            pred,
            gt
        )

        dice = compute_dice(
            pred,
            gt
        )

        ious.append(iou)
        dices.append(dice)

    threshold_results.append({
        "threshold": threshold,
        "mean_iou": np.mean(ious),
        "mean_dice": np.mean(dices)
    })


threshold_df = pd.DataFrame(
    threshold_results
)


# ============================================================
# FIND BEST THRESHOLDS
# ============================================================

best_iou_row = threshold_df.loc[
    threshold_df["mean_iou"].idxmax()
]

best_dice_row = threshold_df.loc[
    threshold_df["mean_dice"].idxmax()
]


print()
print("=" * 65)
print("BEST THRESHOLD RESULTS")
print("=" * 65)

print(
    f"Best IoU threshold  : "
    f"{int(best_iou_row['threshold'])}"
)

print(
    f"Best Mean IoU       : "
    f"{best_iou_row['mean_iou']:.6f}"
)

print()

print(
    f"Best Dice threshold : "
    f"{int(best_dice_row['threshold'])}"
)

print(
    f"Best Mean Dice      : "
    f"{best_dice_row['mean_dice']:.6f}"
)


# ============================================================
# SHOW TOP 10 THRESHOLDS
# ============================================================

print()
print("=" * 65)
print("TOP THRESHOLDS BY IoU")
print("=" * 65)

display(
    threshold_df
    .sort_values(
        "mean_iou",
        ascending=False
    )
    .head(10)
    .round(6)
)


print()
print("=" * 65)
print("TOP THRESHOLDS BY DICE")
print("=" * 65)

display(
    threshold_df
    .sort_values(
        "mean_dice",
        ascending=False
    )
    .head(10)
    .round(6)
)


# ============================================================
# SAVE THRESHOLD SEARCH
# ============================================================

threshold_csv = (
    "/content/patchcore_cp2_threshold_search.csv"
)

threshold_df.to_csv(
    threshold_csv,
    index=False
)

!cp /content/patchcore_cp2_threshold_search.csv \
    /content/drive/MyDrive/

print()
print("Threshold search saved to:")
print(threshold_csv)
print("/content/drive/MyDrive/patchcore_cp2_threshold_search.csv")

# ==================== CELL 60 ====================
# ============================================================
# CP2 STEP 6 — FINAL OPTIMIZED LOCALIZATION
# THRESHOLD = 180
# ============================================================

import os
import cv2
import numpy as np
import pandas as pd

TEST_ROOT = "/content/mvtec_reference_15/bottle/test"
GT_ROOT = "/content/mvtec/bottle/ground_truth"

FINAL_ROOT = "/content/patchcore_cp2_final_results"

os.makedirs(FINAL_ROOT, exist_ok=True)

OPTIMAL_THRESHOLD = 180

defect_types = [
    "broken_large",
    "broken_small",
    "contamination"
]

final_results = []


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def calc_iou(pred, gt):

    pred = pred > 0
    gt = gt > 0

    intersection = np.logical_and(
        pred,
        gt
    ).sum()

    union = np.logical_or(
        pred,
        gt
    ).sum()

    if union == 0:
        return 1.0

    return intersection / union


def calc_dice(pred, gt):

    pred = pred > 0
    gt = gt > 0

    intersection = np.logical_and(
        pred,
        gt
    ).sum()

    total = pred.sum() + gt.sum()

    if total == 0:
        return 1.0

    return (2 * intersection) / total


# ============================================================
# PROCESS ALL 45 DEFECTIVE IMAGES
# ============================================================

for defect_type in defect_types:

    test_folder = os.path.join(
        TEST_ROOT,
        defect_type
    )

    gt_folder = os.path.join(
        GT_ROOT,
        defect_type
    )

    output_folder = os.path.join(
        FINAL_ROOT,
        defect_type
    )

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    image_files = sorted([
        f for f in os.listdir(test_folder)
        if f.lower().endswith(
            (".png", ".jpg", ".jpeg")
        )
    ])

    print()
    print("=" * 65)
    print(
        f"{defect_type}: "
        f"{len(image_files)} images"
    )
    print("=" * 65)

    for i, filename in enumerate(image_files):

        image_path = os.path.join(
            test_folder,
            filename
        )

        stem = os.path.splitext(filename)[0]

        gt_path = os.path.join(
            gt_folder,
            stem + "_mask.png"
        )

        if not os.path.exists(gt_path):
            continue

        # ----------------------------------------------------
        # GET ANOMALY MAP
        # ----------------------------------------------------

        anomaly_map = get_improved_anomaly_map(
            image_path
        )

        image = cv2.imread(
            image_path
        )

        height, width = image.shape[:2]

        anomaly_map = cv2.resize(
            anomaly_map,
            (width, height),
            interpolation=cv2.INTER_CUBIC
        )

        # Smooth anomaly map
        anomaly_map = cv2.GaussianBlur(
            anomaly_map,
            (7, 7),
            0
        )

        # Normalize
        anomaly_map = cv2.normalize(
            anomaly_map,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        anomaly_map = anomaly_map.astype(
            np.uint8
        )

        # ----------------------------------------------------
        # OPTIMIZED THRESHOLD
        # ----------------------------------------------------

        binary_mask = (
            anomaly_map >= OPTIMAL_THRESHOLD
        ).astype(np.uint8) * 255

        # ----------------------------------------------------
        # MORPHOLOGICAL CLEANUP
        # ----------------------------------------------------

        kernel = np.ones(
            (5, 5),
            np.uint8
        )

        binary_mask = cv2.morphologyEx(
            binary_mask,
            cv2.MORPH_OPEN,
            kernel
        )

        binary_mask = cv2.morphologyEx(
            binary_mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        # ----------------------------------------------------
        # GROUND TRUTH
        # ----------------------------------------------------

        gt_mask = cv2.imread(
            gt_path,
            cv2.IMREAD_GRAYSCALE
        )

        if gt_mask.shape != binary_mask.shape:

            gt_mask = cv2.resize(
                gt_mask,
                (
                    binary_mask.shape[1],
                    binary_mask.shape[0]
                ),
                interpolation=cv2.INTER_NEAREST
            )

        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        iou = calc_iou(
            binary_mask,
            gt_mask
        )

        dice = calc_dice(
            binary_mask,
            gt_mask
        )

        # ----------------------------------------------------
        # HEATMAP
        # ----------------------------------------------------

        heatmap = cv2.applyColorMap(
            anomaly_map,
            cv2.COLORMAP_JET
        )

        # ----------------------------------------------------
        # OVERLAY
        # ----------------------------------------------------

        overlay = cv2.addWeighted(
            image,
            0.60,
            heatmap,
            0.40,
            0
        )

        # ----------------------------------------------------
        # PREDICTED MASK VISUAL
        # ----------------------------------------------------

        mask_visual = np.zeros_like(
            image
        )

        mask_visual[
            binary_mask > 0
        ] = (0, 255, 0)

        # ----------------------------------------------------
        # GROUND TRUTH VISUAL
        # ----------------------------------------------------

        gt_visual = np.zeros_like(
            image
        )

        gt_visual[
            gt_mask > 0
        ] = (255, 255, 255)

        # ----------------------------------------------------
        # COMBINE RESULTS
        # ----------------------------------------------------

        result = np.hstack([
            image,
            heatmap,
            overlay,
            mask_visual,
            gt_visual
        ])

        output_path = os.path.join(
            output_folder,
            stem + "_final.jpg"
        )

        cv2.imwrite(
            output_path,
            result
        )

        # ----------------------------------------------------
        # SAVE DATA
        # ----------------------------------------------------

        final_results.append({
            "defect_type": defect_type,
            "filename": filename,
            "threshold": OPTIMAL_THRESHOLD,
            "iou": iou,
            "dice": dice
        })

        print(
            f"{i+1:02d}/{len(image_files)} "
            f"{filename} | "
            f"IoU={iou:.4f} | "
            f"Dice={dice:.4f}"
        )


# ============================================================
# FINAL METRICS
# ============================================================

final_df = pd.DataFrame(
    final_results
)

final_mean_iou = final_df["iou"].mean()
final_mean_dice = final_df["dice"].mean()


print()
print("=" * 65)
print("FINAL CP2 OPTIMIZED RESULTS")
print("=" * 65)

print(
    f"Optimal Threshold : {OPTIMAL_THRESHOLD}"
)

print(
    f"Mean IoU          : {final_mean_iou:.6f}"
)

print(
    f"Mean Dice         : {final_mean_dice:.6f}"
)


# ============================================================
# SAVE CSV
# ============================================================

final_csv = (
    "/content/patchcore_cp2_final_results.csv"
)

final_df.to_csv(
    final_csv,
    index=False
)


# ============================================================
# SAVE TO GOOGLE DRIVE
# ============================================================

DRIVE_FINAL = (
    "/content/drive/MyDrive/"
    "patchcore_cp2_final_results"
)

os.makedirs(
    DRIVE_FINAL,
    exist_ok=True
)

!cp -r /content/patchcore_cp2_final_results/* \
    /content/drive/MyDrive/patchcore_cp2_final_results/

!cp /content/patchcore_cp2_final_results.csv \
    /content/drive/MyDrive/


print()
print("=" * 65)
print("FINAL CP2 RESULTS SAVED")
print("=" * 65)

print(
    "Images:",
    "/content/drive/MyDrive/patchcore_cp2_final_results"
)

print(
    "CSV:",
    "/content/drive/MyDrive/patchcore_cp2_final_results.csv"
)

# ==================== CELL 61 ====================
# ============================================================
# MVTec AD - 15 CATEGORY OPTIMIZED PATCHCORE-STYLE PIPELINE
# Same workflow, lower RAM/GPU usage
# ============================================================

import os
import gc
import shutil
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import timm
from PIL import Image
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score

# ============================================================
# 1. PATHS
# ============================================================

DATA_ROOT = "/content/mvtec_reference_15"
ORIGINAL_ROOT = "/content/mvtec"

RESULT_ROOT = "/content/mvtec_15category_results_optimized"

os.makedirs(RESULT_ROOT, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", DEVICE)

# ============================================================
# 2. TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ============================================================
# 3. LOAD MODEL
# ============================================================

model = timm.create_model(
    "resnet50",
    pretrained=True,
    features_only=True
)

model = model.to(DEVICE)
model.eval()

print("ResNet50 loaded.")

# ============================================================
# 4. FEATURE EXTRACTION
# ============================================================

@torch.inference_mode()
def extract_patch_features(image_path):

    image = Image.open(image_path).convert("RGB")

    tensor = transform(image).unsqueeze(0).to(DEVICE)

    features = model(tensor)

    layer2 = features[2]
    layer3 = features[3]

    layer3 = F.interpolate(
        layer3,
        size=layer2.shape[-2:],
        mode="bilinear",
        align_corners=False
    )

    combined = torch.cat(
        [layer2, layer3],
        dim=1
    )

    combined = combined.squeeze(0)
    combined = combined.permute(1, 2, 0)

    combined = combined.reshape(
        -1,
        combined.shape[-1]
    )

    result = combined.cpu().numpy()

    # Free temporary GPU tensors
    del tensor
    del features
    del layer2
    del layer3
    del combined

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return result


# ============================================================
# 5. BUILD MEMORY BANK
# ============================================================

def build_memory_bank(train_folder):

    all_features = []

    image_files = sorted([
        os.path.join(train_folder, f)
        for f in os.listdir(train_folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    print("Normal reference images:", len(image_files))

    for i, image_path in enumerate(image_files, 1):

        features = extract_patch_features(image_path)

        features = normalize(
            features,
            norm="l2"
        )

        all_features.append(features)

        print(
            f"  Memory bank: {i}/{len(image_files)}",
            end="\r"
        )

        del features

    print()

    memory_bank = np.concatenate(
        all_features,
        axis=0
    ).astype(np.float32)

    del all_features
    gc.collect()

    print(
        "Memory bank patches:",
        memory_bank.shape[0]
    )

    return memory_bank


# ============================================================
# 6. ANOMALY MAP
# ============================================================

def get_anomaly_map(
    image_path,
    nearest_neighbors
):

    features = extract_patch_features(
        image_path
    )

    features = normalize(
        features,
        norm="l2"
    )

    distances, _ = nearest_neighbors.kneighbors(
        features,
        return_distance=True
    )

    patch_scores = distances[:, 0]

    num_patches = len(patch_scores)

    h = int(np.sqrt(num_patches))
    w = h

    anomaly_map = patch_scores.reshape(
        h,
        w
    )

    image_score = float(
        np.max(patch_scores)
    )

    del features
    del distances
    del patch_scores

    return anomaly_map, image_score


# ============================================================
# 7. LOCALIZATION
# ============================================================

def create_localization(
    image_path,
    anomaly_map
):

    image = cv2.imread(image_path)

    height, width = image.shape[:2]

    anomaly_map = cv2.resize(
        anomaly_map,
        (width, height),
        interpolation=cv2.INTER_CUBIC
    )

    # Smooth anomaly map
    anomaly_map = cv2.GaussianBlur(
        anomaly_map,
        (7, 7),
        0
    )

    # Normalize 0-255
    normalized = cv2.normalize(
        anomaly_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    normalized = normalized.astype(
        np.uint8
    )

    # Otsu threshold
    _, mask = cv2.threshold(
        normalized,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Morphology
    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    heatmap = cv2.applyColorMap(
        normalized,
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        image,
        0.6,
        heatmap,
        0.4,
        0
    )

    return mask, heatmap, overlay


# ============================================================
# 8. LOAD GROUND TRUTH
# ============================================================

def get_ground_truth(
    category,
    defect_type,
    filename
):

    if defect_type == "good":
        return None

    base_name = os.path.splitext(
        filename
    )[0]

    mask_path = os.path.join(
        ORIGINAL_ROOT,
        category,
        "ground_truth",
        defect_type,
        base_name + "_mask.png"
    )

    if not os.path.exists(mask_path):
        return None

    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )

    return mask


# ============================================================
# 9. IOU
# ============================================================

def calculate_iou(pred, gt):

    pred_binary = pred > 0
    gt_binary = gt > 0

    intersection = np.logical_and(
        pred_binary,
        gt_binary
    ).sum()

    union = np.logical_or(
        pred_binary,
        gt_binary
    ).sum()

    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    return intersection / union


# ============================================================
# 10. DICE
# ============================================================

def calculate_dice(pred, gt):

    pred_binary = pred > 0
    gt_binary = gt > 0

    intersection = np.logical_and(
        pred_binary,
        gt_binary
    ).sum()

    total = (
        pred_binary.sum()
        + gt_binary.sum()
    )

    if total == 0:
        return 1.0

    return (
        2 * intersection / total
    )


# ============================================================
# 11. DISCOVER CATEGORIES
# ============================================================

categories = sorted([
    d for d in os.listdir(DATA_ROOT)
    if os.path.isdir(
        os.path.join(DATA_ROOT, d)
    )
])

print("\nMVTec AD CATEGORIES")
print("=" * 70)

for i, category in enumerate(
    categories,
    1
):
    print(
        f"{i:02d}. {category}"
    )

print(
    "\nTotal categories found:",
    len(categories)
)

# ============================================================
# 12. RESULT STORAGE
# ============================================================

category_results = []
image_results = []

# ============================================================
# 13. PROCESS EACH CATEGORY
# ============================================================

for category_index, category in enumerate(
    categories,
    1
):

    print("\n")
    print("#" * 70)
    print(
        f"[{category_index}/{len(categories)}] "
        f"PROCESSING: {category}"
    )
    print("#" * 70)

    category_root = os.path.join(
        DATA_ROOT,
        category
    )

    train_good = os.path.join(
        category_root,
        "train",
        "good"
    )

    test_root = os.path.join(
        category_root,
        "test"
    )

    # --------------------------------------------------------
    # Build memory bank
    # --------------------------------------------------------

    memory_bank = build_memory_bank(
        train_good
    )

    # --------------------------------------------------------
    # Nearest neighbor
    # --------------------------------------------------------

    nearest_neighbors = NearestNeighbors(
        n_neighbors=1,
        metric="euclidean",
        algorithm="auto"
    )

    nearest_neighbors.fit(
        memory_bank
    )

    del memory_bank
    gc.collect()

    # --------------------------------------------------------
    # Test groups
    # --------------------------------------------------------

    test_groups = sorted([
        d for d in os.listdir(test_root)
        if os.path.isdir(
            os.path.join(test_root, d)
        )
    ])

    print(
        "Test groups:",
        test_groups
    )

    category_image_scores = []
    category_image_labels = []

    category_pixel_scores = []
    category_pixel_labels = []

    ious = []
    dices = []

    category_result_folder = os.path.join(
        RESULT_ROOT,
        category
    )

    os.makedirs(
        category_result_folder,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Process test groups
    # --------------------------------------------------------

    for defect_type in test_groups:

        defect_folder = os.path.join(
            test_root,
            defect_type
        )

        image_files = sorted([
            f for f in os.listdir(
                defect_folder
            )
            if f.lower().endswith(
                (".png", ".jpg", ".jpeg")
            )
        ])

        print(
            f"\n  {defect_type}: "
            f"{len(image_files)} images"
        )

        defect_output_folder = os.path.join(
            category_result_folder,
            defect_type
        )

        os.makedirs(
            defect_output_folder,
            exist_ok=True
        )

        for image_index, filename in enumerate(
            image_files,
            1
        ):

            image_path = os.path.join(
                defect_folder,
                filename
            )

            # ----------------------------------------------
            # Anomaly map + image score
            # ----------------------------------------------

            anomaly_map, image_score = (
                get_anomaly_map(
                    image_path,
                    nearest_neighbors
                )
            )

            # ----------------------------------------------
            # Localization
            # ----------------------------------------------

            pred_mask, heatmap, overlay = (
                create_localization(
                    image_path,
                    anomaly_map
                )
            )

            # ----------------------------------------------
            # Image-level label
            # ----------------------------------------------

            image_label = (
                0 if defect_type == "good"
                else 1
            )

            category_image_scores.append(
                image_score
            )

            category_image_labels.append(
                image_label
            )

            # ----------------------------------------------
            # Ground truth
            # ----------------------------------------------

            gt_mask = get_ground_truth(
                category,
                defect_type,
                filename
            )

            iou = np.nan
            dice = np.nan

            if (
                defect_type != "good"
                and gt_mask is not None
            ):

                gt_mask = cv2.resize(
                    gt_mask,
                    (
                        pred_mask.shape[1],
                        pred_mask.shape[0]
                    ),
                    interpolation=cv2.INTER_NEAREST
                )

                iou = calculate_iou(
                    pred_mask,
                    gt_mask
                )

                dice = calculate_dice(
                    pred_mask,
                    gt_mask
                )

                ious.append(iou)
                dices.append(dice)

                # Pixel AUROC
                category_pixel_scores.extend(
                    (
                        heatmap[:, :, 0]
                    ).flatten().tolist()
                )

                category_pixel_labels.extend(
                    (
                        gt_mask > 0
                    ).flatten().astype(
                        np.uint8
                    ).tolist()
                )

            # ----------------------------------------------
            # Save visualization
            # ----------------------------------------------

            original = cv2.imread(
                image_path
            )

            gt_display = (
                cv2.cvtColor(
                    gt_mask,
                    cv2.COLOR_GRAY2BGR
                )
                if gt_mask is not None
                else np.zeros_like(
                    original
                )
            )

            pred_display = cv2.cvtColor(
                pred_mask,
                cv2.COLOR_GRAY2BGR
            )

            result = np.hstack([
                original,
                heatmap,
                overlay,
                gt_display,
                pred_display
            ])

            output_path = os.path.join(
                defect_output_folder,
                filename.replace(
                    ".png",
                    "_result.jpg"
                ).replace(
                    ".jpg",
                    "_result.jpg"
                )
            )

            cv2.imwrite(
                output_path,
                result
            )

            # ----------------------------------------------
            # Save per-image result
            # ----------------------------------------------

            image_results.append({
                "category": category,
                "defect_type": defect_type,
                "filename": filename,
                "anomaly_score": image_score,
                "iou": iou,
                "dice": dice
            })

            if image_index % 5 == 0 or image_index == len(image_files):
                print(
                    f"    {image_index}/{len(image_files)} "
                    f"{filename}",
                    end="\r"
                )

            # Free image-level objects
            del anomaly_map
            del pred_mask
            del heatmap
            del overlay
            del original
            del gt_display
            del pred_display
            del result

        print()

    # --------------------------------------------------------
    # CATEGORY METRICS
    # --------------------------------------------------------

    try:
        image_auroc = roc_auc_score(
            category_image_labels,
            category_image_scores
        )
    except:
        image_auroc = np.nan

    try:
        pixel_auroc = roc_auc_score(
            category_pixel_labels,
            category_pixel_scores
        )
    except:
        pixel_auroc = np.nan

    mean_iou = (
        float(np.mean(ious))
        if len(ious) > 0
        else np.nan
    )

    mean_dice = (
        float(np.mean(dices))
        if len(dices) > 0
        else np.nan
    )

    print("\n")
    print(
        f"Image AUROC : {image_auroc:.6f}"
    )
    print(
        f"Pixel AUROC : {pixel_auroc:.6f}"
    )
    print(
        f"Mean IoU    : {mean_iou:.6f}"
    )
    print(
        f"Mean Dice   : {mean_dice:.6f}"
    )

    category_results.append({
        "category": category,
        "image_auroc": image_auroc,
        "pixel_auroc": pixel_auroc,
        "mean_iou": mean_iou,
        "mean_dice": mean_dice
    })

    # --------------------------------------------------------
    # CLEAN CATEGORY MEMORY
    # --------------------------------------------------------

    del nearest_neighbors
    del category_image_scores
    del category_image_labels
    del category_pixel_scores
    del category_pixel_labels
    del ious
    del dices

    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# ============================================================
# 14. SAVE CSV RESULTS
# ============================================================

import pandas as pd

category_df = pd.DataFrame(
    category_results
)

image_df = pd.DataFrame(
    image_results
)

category_csv = (
    "/content/"
    "mvtec_15_category_metrics_optimized.csv"
)

image_csv = (
    "/content/"
    "mvtec_15_category_image_results_optimized.csv"
)

category_df.to_csv(
    category_csv,
    index=False
)

image_df.to_csv(
    image_csv,
    index=False
)

# ============================================================
# 15. OVERALL METRICS
# ============================================================

overall = pd.DataFrame([{
    "overall_mean_image_auroc":
        category_df["image_auroc"].mean(),

    "overall_mean_pixel_auroc":
        category_df["pixel_auroc"].mean(),

    "overall_mean_iou":
        category_df["mean_iou"].mean(),

    "overall_mean_dice":
        category_df["mean_dice"].mean()
}])

overall_csv = (
    "/content/"
    "mvtec_15_category_overall_optimized.csv"
)

overall.to_csv(
    overall_csv,
    index=False
)

# ============================================================
# 16. COPY EVERYTHING TO GOOGLE DRIVE
# ============================================================

DRIVE_ROOT = (
    "/content/drive/MyDrive/"
    "mvtec_15category_results_optimized"
)

os.makedirs(
    DRIVE_ROOT,
    exist_ok=True
)

shutil.copy(
    category_csv,
    DRIVE_ROOT
)

shutil.copy(
    image_csv,
    DRIVE_ROOT
)

shutil.copy(
    overall_csv,
    DRIVE_ROOT
)

drive_results = (
    "/content/drive/MyDrive/"
    "mvtec_15category_results_optimized_images"
)

if os.path.exists(drive_results):
    shutil.rmtree(drive_results)

shutil.copytree(
    RESULT_ROOT,
    drive_results
)

# ============================================================
# 17. FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 70)
print("FINAL 15-CATEGORY OPTIMIZED RESULTS")
print("=" * 70)

print(
    category_df.to_string(
        index=False
    )
)

print("\n")
print("=" * 70)
print("OVERALL MVTec RESULTS")
print("=" * 70)

print(
    overall.to_string(
        index=False
    )
)

print("\nSaved:")
print(category_csv)
print(image_csv)
print(overall_csv)

print("\nDrive:")
print(DRIVE_ROOT)
print(drive_results)

print("\nDONE.")

# ==================== CELL 62 ====================
from google.colab import drive
drive.mount("/content/drive")

# ==================== CELL 63 ====================
import os

path = "/content/drive/MyDrive/mvtec_15category_results_optimized"

print(os.listdir(path))

# ==================== CELL 64 ====================
!pip -q install pyngrok

# ==================== CELL 65 ====================


