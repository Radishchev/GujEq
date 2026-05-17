import cv2
import numpy as np
from pathlib import Path
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import shutil

# =========================================================
# CONFIG
# =========================================================

ROOT_DIR = Path("/home/aurlin/Projects/AI_Hackathon")

DATASET_DIR = ROOT_DIR / "datasets" / "master_dataset"

REJECTED_DIR = ROOT_DIR / "datasets" / "rejected_samples"

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".bmp"]

# =========================================================
# THRESHOLDS
# =========================================================

MIN_WHITE_PIXELS = 20
MIN_NONZERO_RATIO = 0.003
MIN_CONTOUR_AREA = 10

# Minus-specific thresholds
MINUS_MIN_WIDTH = 12
MINUS_MAX_HEIGHT = 20

# =========================================================
# CREATE REJECTED FOLDERS
# =========================================================

REJECTED_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# GET IMAGE TASKS
# =========================================================

tasks = []

for class_dir in DATASET_DIR.iterdir():

    if not class_dir.is_dir():
        continue

    for image_path in class_dir.iterdir():

        if image_path.suffix.lower() in IMAGE_EXTENSIONS:

            tasks.append((
                image_path,
                class_dir.name
            ))

print(f"\nFound {len(tasks)} images.")

# =========================================================
# IMAGE VALIDATION
# =========================================================

def is_bad_image(img, class_name):

    # -----------------------------------------------------
    # Basic pixel checks
    # -----------------------------------------------------

    white_pixels = cv2.countNonZero(img)

    nonzero_ratio = white_pixels / (img.shape[0] * img.shape[1])

    if white_pixels < MIN_WHITE_PIXELS:
        return True

    if nonzero_ratio < MIN_NONZERO_RATIO:
        return True

    # -----------------------------------------------------
    # Contour analysis
    # -----------------------------------------------------

    contours, _ = cv2.findContours(
        img,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return True

    largest_contour = max(contours, key=cv2.contourArea)

    contour_area = cv2.contourArea(largest_contour)

    if contour_area < MIN_CONTOUR_AREA:
        return True

    # -----------------------------------------------------
    # Minus-specific checks
    # -----------------------------------------------------

    if class_name == "minus":

        x, y, w, h = cv2.boundingRect(largest_contour)

        # Too narrow
        if w < MINUS_MIN_WIDTH:
            return True

        # Too tall
        if h > MINUS_MAX_HEIGHT:
            return True

    return False

# =========================================================
# WORKER FUNCTION
# =========================================================

def process_image(task):

    image_path, class_name = task

    try:

        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if img is None:
            return ("corrupted", image_path)

        _, img = cv2.threshold(
            img,
            127,
            255,
            cv2.THRESH_BINARY
        )

        bad = is_bad_image(img, class_name)

        if bad:

            rejected_class_dir = REJECTED_DIR / class_name
            rejected_class_dir.mkdir(parents=True, exist_ok=True)

            destination = rejected_class_dir / image_path.name

            shutil.move(str(image_path), str(destination))

            return ("rejected", image_path)

        return ("kept", image_path)

    except Exception as e:
        return ("error", f"{image_path} -> {e}")

# =========================================================
# MULTIPROCESSING
# =========================================================

if __name__ == "__main__":

    print("\nCleaning dataset...")

    num_workers = max(cpu_count() - 2, 1)

    kept = 0
    rejected = 0
    errors = 0

    with Pool(num_workers) as pool:

        results = list(
            tqdm(
                pool.imap_unordered(process_image, tasks),
                total=len(tasks)
            )
        )

    # =====================================================
    # STATS
    # =====================================================

    for status, info in results:

        if status == "kept":
            kept += 1

        elif status == "rejected":
            rejected += 1

        elif status in ["corrupted", "error"]:
            errors += 1
            print(f"\n{status.upper()}: {info}")

    print("\n=================================================")
    print("DATASET CLEANING COMPLETE")
    print("=================================================")
    print(f"Kept Images      : {kept}")
    print(f"Rejected Images  : {rejected}")
    print(f"Errors           : {errors}")
    print(f"Rejected Folder  : {REJECTED_DIR}")
    print("=================================================")
