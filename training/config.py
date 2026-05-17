from pathlib import Path
import torch

# =========================================================
# PROJECT PATHS
# =========================================================

ROOT_DIR = Path("/home/aurlin/Projects/AI_Hackathon")

DATASET_DIR = ROOT_DIR / "datasets" / "master_dataset"

CHECKPOINT_DIR = ROOT_DIR / "training" / "checkpoints"

LOG_DIR = ROOT_DIR / "training" / "logs"

OUTPUT_DIR = ROOT_DIR / "outputs"

# =========================================================
# DATA CONFIG
# =========================================================

IMAGE_SIZE = 64

NUM_CHANNELS = 1

NUM_CLASSES = 15

# =========================================================
# CLASS LABELS
# =========================================================

CLASS_TO_IDX = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "plus": 10,
    "minus": 11,
    "multiply": 12,
    "divide": 13,
    "equals": 14,
}

IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}

# =========================================================
# TRAINING CONFIG
# =========================================================

BATCH_SIZE = 16

LEARNING_RATE = 0.001

NUM_EPOCHS = 3

TRAIN_SPLIT = 0.8

VAL_SPLIT = 0.2

RANDOM_SEED = 42

MAX_IMAGES_PER_CLASS = 500

# =========================================================
# DEVICE CONFIG
# =========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================================
# DATALOADER CONFIG
# =========================================================

NUM_WORKERS = 0

PIN_MEMORY = True

# =========================================================
# MODEL CONFIG
# =========================================================

DROPOUT = 0.3

# =========================================================
# EARLY STOPPING
# =========================================================

EARLY_STOPPING_PATIENCE = 5

# =========================================================
# CHECKPOINT FILES
# =========================================================

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"

LAST_MODEL_PATH = CHECKPOINT_DIR / "last_model.pth"

# =========================================================
# CREATE REQUIRED DIRECTORIES
# =========================================================

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

LOG_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# PRINT CONFIG
# =========================================================

if __name__ == "__main__":

    print("=================================================")
    print("CONFIGURATION")
    print("=================================================")

    print(f"Dataset Path : {DATASET_DIR}")
    print(f"Device       : {DEVICE}")
    print(f"Classes      : {NUM_CLASSES}")
    print(f"Batch Size   : {BATCH_SIZE}")
    print(f"Epochs       : {NUM_EPOCHS}")

    print("=================================================")
