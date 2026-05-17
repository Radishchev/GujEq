import random
from pathlib import Path

import cv2
import torch
import numpy as np

from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

from config import (
    DATASET_DIR,
    CLASS_TO_IDX,
    IMAGE_SIZE,
    TRAIN_SPLIT,
    RANDOM_SEED,
    BATCH_SIZE,
    NUM_WORKERS,
    PIN_MEMORY,
    MAX_IMAGES_PER_CLASS,
)

# =========================================================
# REPRODUCIBILITY
# =========================================================

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# =========================================================
# DATA AUGMENTATION
# =========================================================

train_transforms = transforms.Compose([

    transforms.ToPILImage(),

    transforms.RandomRotation(degrees=10),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.08, 0.08),
        scale=(0.9, 1.1),
    ),

    transforms.ToTensor(),

    transforms.Normalize(mean=[0.5], std=[0.5]),
])

# ---------------------------------------------------------

val_transforms = transforms.Compose([

    transforms.ToPILImage(),

    transforms.ToTensor(),

    transforms.Normalize(mean=[0.5], std=[0.5]),
])

# =========================================================
# DATASET CLASS
# =========================================================

class GujaratiMathDataset(Dataset):

    def __init__(self, image_paths, labels, transform=None):

        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):

        return len(self.image_paths)

    def __getitem__(self, idx):

        image_path = self.image_paths[idx]

        label = self.labels[idx]

        # -------------------------------------------------
        # READ IMAGE
        # -------------------------------------------------

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

        # -------------------------------------------------
        # RESIZE SAFETY
        # -------------------------------------------------

        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

        # -------------------------------------------------
        # TRANSFORMS
        # -------------------------------------------------

        if self.transform:
            image = self.transform(image)

        return image, label

# =========================================================
# LOAD DATASET
# =========================================================

def load_dataset():

    image_paths = []
    labels = []

    print("\nLoading dataset...")

    for class_name, class_idx in CLASS_TO_IDX.items():

        class_dir = DATASET_DIR / class_name

        if not class_dir.exists():
            print(f"WARNING: Missing folder {class_dir}")
            continue

        files = list(class_dir.glob("*"))

# -----------------------------------------------------
# LIMIT IMAGES FOR FAST CPU TESTING
# -----------------------------------------------------

        random.shuffle(files)

        files = files[:MAX_IMAGES_PER_CLASS]
        print(f"{class_name}: {len(files)} images")

        for image_path in files:

            if image_path.suffix.lower() not in [
                ".png",
                ".jpg",
                ".jpeg",
                ".bmp"
            ]:
                continue

            image_paths.append(image_path)

            labels.append(class_idx)

    print(f"\nTotal images loaded: {len(image_paths)}")

    return image_paths, labels

# =========================================================
# CREATE DATALOADERS
# =========================================================

def create_dataloaders():

    image_paths, labels = load_dataset()

    # -----------------------------------------------------
    # FULL DATASET
    # -----------------------------------------------------

    full_dataset = GujaratiMathDataset(
        image_paths=image_paths,
        labels=labels,
        transform=None
    )

    # -----------------------------------------------------
    # SPLIT
    # -----------------------------------------------------

    train_size = int(TRAIN_SPLIT * len(full_dataset))

    val_size = len(full_dataset) - train_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )

    # -----------------------------------------------------
    # APPLY TRANSFORMS
    # -----------------------------------------------------

    train_dataset.dataset.transform = train_transforms

    val_dataset.dataset.transform = val_transforms

    # -----------------------------------------------------
    # DATALOADERS
    # -----------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    return train_loader, val_loader

# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    train_loader, val_loader = create_dataloaders()

    print("\n=================================================")
    print("DATALOADER TEST")
    print("=================================================")

    print(f"Train batches : {len(train_loader)}")
    print(f"Val batches   : {len(val_loader)}")

    images, labels = next(iter(train_loader))

    print(f"\nBatch image shape : {images.shape}")
    print(f"Batch labels shape: {labels.shape}")

    print("=================================================")
