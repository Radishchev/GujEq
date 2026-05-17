import torch
import torch.nn as nn

from config import (
    NUM_CLASSES,
    DROPOUT,
)

# =========================================================
# CNN MODEL
# =========================================================

class GujaratiCNN(nn.Module):

    def __init__(self):

        super().__init__()

        # =================================================
        # FEATURE EXTRACTOR
        # =================================================

        self.features = nn.Sequential(

            # ---------------------------------------------
            # BLOCK 1
            # Input:
            # [B, 1, 64, 64]
            # ---------------------------------------------

            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2),

            # Output:
            # [B, 32, 32, 32]

            # ---------------------------------------------
            # BLOCK 2
            # ---------------------------------------------

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2),

            # Output:
            # [B, 64, 16, 16]

            # ---------------------------------------------
            # BLOCK 3
            # ---------------------------------------------

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2),

            # Output:
            # [B, 128, 8, 8]

            # ---------------------------------------------
            # BLOCK 4
            # ---------------------------------------------

            nn.Conv2d(
                in_channels=128,
                out_channels=256,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(256),

            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2),

            # Output:
            # [B, 256, 4, 4]
        )

        # =================================================
        # CLASSIFIER
        # =================================================

        self.classifier = nn.Sequential(

            nn.Flatten(),

            # 256 * 4 * 4 = 4096

            nn.Linear(256 * 4 * 4, 512),

            nn.ReLU(),

            nn.Dropout(DROPOUT),

            nn.Linear(512, 256),

            nn.ReLU(),

            nn.Dropout(DROPOUT),

            nn.Linear(256, NUM_CLASSES)
        )

    # =====================================================
    # FORWARD PASS
    # =====================================================

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x

# =========================================================
# MODEL SUMMARY TEST
# =========================================================

if __name__ == "__main__":

    model = GujaratiCNN()

    print("=================================================")
    print("MODEL SUMMARY")
    print("=================================================")

    print(model)

    print("=================================================")

    # -----------------------------------------------------
    # TEST INPUT
    # -----------------------------------------------------

    dummy_input = torch.randn(8, 1, 64, 64)

    output = model(dummy_input)

    print(f"\nInput Shape : {dummy_input.shape}")

    print(f"Output Shape: {output.shape}")

    print("\nExpected Output Shape:")
    print("[batch_size, num_classes]")

    print("=================================================")
