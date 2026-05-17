import os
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

OUTPUT_DIR = ROOT_DIR / "datasets" / "master_dataset"

IMAGE_SIZE = 64

# =========================================================
# DATASET SOURCES
# =========================================================

DATASET_CONFIG = [

    # -----------------------------------------------------
    # BLACK BACKGROUND -> WHITE SYMBOL
    # -----------------------------------------------------

    {
        "path": ROOT_DIR / "Dataset" / "processed_dataset2",
        "invert": False,
        "mapping": {
            "0": "0",
            "1": "1",
            "2": "2",
            "3": "3",
            "4": "4",
            "5": "5",
            "6": "6",
            "7": "7",
            "8": "8",
            "9": "9",
        }
    },

    {
        "path": ROOT_DIR / "Dataset" / "symbol_dataset",
        "invert": False,
        "mapping": {
            "plus": "plus",
            "minus": "minus",
            "multiply": "multiply",
            "divide": "divide",
            "equals": "equals",
        }
    },

    # -----------------------------------------------------
    # WHITE BACKGROUND -> BLACK SYMBOL
    # -----------------------------------------------------

    {
        "path": ROOT_DIR / "Dataset" / "dataset",
        "invert": True,
        "mapping": {
            "0": "0",
            "1": "1",
            "2": "2",
            "3": "3",
            "4": "4",
            "5": "5",
            "6": "6",
            "7": "7",
            "8": "8",
            "9": "9",

            "add": "plus",
            "sub": "minus",
            "mul": "multiply",
            "div": "divide",
            "eq": "equals",
        }
    },

    {
        "path": ROOT_DIR / "Dataset" / "Gujarat-HWD A Dataset of Gujarati Handwritten Digi" / "Gujarat-HWD",
        "invert": True,
        "mapping": {
            "ZERO": "0",
            "ONE": "1",
            "TWO": "2",
            "THREE": "3",
            "FOUR": "4",
            "FIVE": "5",
            "SIX": "6",
            "SEVEN": "7",
            "EIGHT": "8",
            "NINE": "9",
        }
    },

    {
        "path": ROOT_DIR / "Dataset" / "gujarati-handwritten-digit-dataset-master",
        "invert": True,
        "mapping": {
            "0_zero": "0",
            "1_one": "1",
            "2_two": "2",
            "3_three": "3",
            "4_four": "4",
            "5_five": "5",
            "6_six": "6",
            "7_seven": "7",
            "8_eight": "8",
            "9_nine": "9",
        }
    }
]

# =========================================================
# CREATE OUTPUT FOLDERS
# =========================================================

CLASSES = [
    "0", "1", "2", "3", "4",
    "5", "6", "7", "8", "9",
    "plus", "minus", "multiply",
    "divide", "equals"
]

for cls in CLASSES:
    (OUTPUT_DIR / cls).mkdir(parents=True, exist_ok=True)

# =========================================================
# IMAGE PROCESSING
# =========================================================

def preprocess_image(image_path, invert=False):

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if img is None:
        return None

    # -----------------------------------------------------
    # Resize preserving aspect ratio
    # -----------------------------------------------------

    h, w = img.shape

    scale = IMAGE_SIZE / max(h, w)

    new_w = int(w * scale)
    new_h = int(h * scale)

    img = cv2.resize(img, (new_w, new_h))

    # -----------------------------------------------------
    # Pad to square
    # -----------------------------------------------------

    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)

    x_offset = (IMAGE_SIZE - new_w) // 2
    y_offset = (IMAGE_SIZE - new_h) // 2

    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = img

    img = canvas

    # -----------------------------------------------------
    # Invert if needed
    # -----------------------------------------------------

    if invert:
        img = 255 - img

    # -----------------------------------------------------
    # Thresholding
    # -----------------------------------------------------

    _, img = cv2.threshold(
        img,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # -----------------------------------------------------
    # Denoising
    # -----------------------------------------------------

    kernel = np.ones((2, 2), np.uint8)

    img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)

    return img


# =========================================================
# FILE COLLECTION
# =========================================================

tasks = []

for dataset in DATASET_CONFIG:

    base_path = dataset["path"]
    invert = dataset["invert"]
    mapping = dataset["mapping"]

    print(f"\nScanning: {base_path}")

    for root, dirs, files in os.walk(base_path):

        folder_name = Path(root).name

        if folder_name not in mapping:
            continue

        target_class = mapping[folder_name]

        for file in files:

            if file.lower().endswith((
                ".png",
                ".jpg",
                ".jpeg",
                ".bmp"
            )):

                full_path = Path(root) / file

                tasks.append((
                    full_path,
                    target_class,
                    invert
                ))

print(f"\nTotal images found: {len(tasks)}")

# =========================================================
# WORKER FUNCTION
# =========================================================

def process_and_save(task):

    image_path, target_class, invert = task

    try:

        img = preprocess_image(image_path, invert)

        if img is None:
            return False

        output_folder = OUTPUT_DIR / target_class

        unique_name = (
            f"{image_path.parent.name}_"
            f"{image_path.stem}_"
            f"{abs(hash(str(image_path)))}.png"
        )

        output_path = output_folder / unique_name

        cv2.imwrite(str(output_path), img)

        return True

    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return False

# =========================================================
# MULTIPROCESSING
# =========================================================

if __name__ == "__main__":

    print("\nStarting preprocessing...")

    num_workers = max(cpu_count() - 2, 1)

    with Pool(num_workers) as pool:

        results = list(
            tqdm(
                pool.imap_unordered(process_and_save, tasks),
                total=len(tasks)
            )
        )

    success_count = sum(results)

    print("\n=================================================")
    print(f"Finished preprocessing")
    print(f"Successfully processed: {success_count}")
    print(f"Failed: {len(tasks) - success_count}")
    print(f"Saved to: {OUTPUT_DIR}")
    print("=================================================")
