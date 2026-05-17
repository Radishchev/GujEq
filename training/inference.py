import cv2
import torch
import numpy as np

from torchvision import transforms

from model import GujaratiCNN

from config import (
    DEVICE,
    IMAGE_SIZE,
    BEST_MODEL_PATH,
    IDX_TO_CLASS,
)

# =========================================================
# IMAGE TRANSFORM
# =========================================================

transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    ),
])

# =========================================================
# LOAD MODEL
# =========================================================

model = GujaratiCNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        BEST_MODEL_PATH,
        map_location=DEVICE
    )
)

model.eval()

print("\n=================================================")
print("MODEL LOADED")
print("=================================================")

# =========================================================
# PREPROCESS IMAGE
# =========================================================

def preprocess_image(image_path):

    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    # -----------------------------------------------------
    # RESIZE
    # -----------------------------------------------------

    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    # -----------------------------------------------------
    # THRESHOLD
    # -----------------------------------------------------

    _, image = cv2.threshold(
        image,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # -----------------------------------------------------
    # NORMALIZE
    # -----------------------------------------------------

    image = transform(image)

    # -----------------------------------------------------
    # ADD BATCH DIMENSION
    # -----------------------------------------------------

    image = image.unsqueeze(0)

    return image

# =========================================================
# PREDICT
# =========================================================

def predict(image_path):

    image = preprocess_image(image_path)

    image = image.to(DEVICE)

    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            1
        )

    predicted_class = IDX_TO_CLASS[
        predicted.item()
    ]

    confidence_score = confidence.item() * 100

    return predicted_class, confidence_score

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print("\nEnter image path:")

    image_path = input("> ").strip()

    predicted_class, confidence = predict(
        image_path
    )

    print("\n=================================================")

    print(f"Prediction : {predicted_class}")

    print(f"Confidence : {confidence:.2f}%")

    print("=================================================")
