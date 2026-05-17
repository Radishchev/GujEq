import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm

from dataset import create_dataloaders
from model import GujaratiCNN

from config import (
    DEVICE,
    LEARNING_RATE,
    NUM_EPOCHS,
    BEST_MODEL_PATH,
    LAST_MODEL_PATH,
    EARLY_STOPPING_PATIENCE,
)

torch.set_num_threads(8)

# =========================================================
# TRAIN FUNCTION
# =========================================================

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer
):

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0

    progress_bar = tqdm(
        train_loader,
        desc="Training",
        leave=False
    )

    for images, labels in progress_bar:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total

        progress_bar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{accuracy:.2f}%"
        })

    epoch_loss = running_loss / len(train_loader)

    epoch_acc = 100 * correct / total

    return epoch_loss, epoch_acc

# =========================================================
# VALIDATION
# =========================================================

def validate(
    model,
    val_loader,
    criterion
):

    model.eval()

    running_loss = 0.0

    correct = 0
    total = 0

    with torch.no_grad():

        progress_bar = tqdm(
            val_loader,
            desc="Validation",
            leave=False
        )

        for images, labels in progress_bar:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

            accuracy = 100 * correct / total

            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{accuracy:.2f}%"
            })

    epoch_loss = running_loss / len(val_loader)

    epoch_acc = 100 * correct / total

    return epoch_loss, epoch_acc

# =========================================================
# MAIN
# =========================================================

def main():

    # -----------------------------------------------------
    # MODEL
    # -----------------------------------------------------

    model = GujaratiCNN().to(DEVICE)

    # -----------------------------------------------------
    # LOSS
    # -----------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    # -----------------------------------------------------
    # OPTIMIZER
    # -----------------------------------------------------

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # -----------------------------------------------------
    # DATALOADERS
    # -----------------------------------------------------

    train_loader, val_loader = create_dataloaders()

    # -----------------------------------------------------
    # TRAINING LOOP
    # -----------------------------------------------------

    best_val_acc = 0.0

    early_stopping_counter = 0

    print("\n=================================================")
    print("STARTING TRAINING")
    print("=================================================")

    for epoch in range(NUM_EPOCHS):

        print(f"\nEpoch [{epoch+1}/{NUM_EPOCHS}]")

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_acc = validate(
            model,
            val_loader,
            criterion
        )

        print(f"\nTrain Loss : {train_loss:.4f}")
        print(f"Train Acc  : {train_acc:.2f}%")

        print(f"Val Loss   : {val_loss:.4f}")
        print(f"Val Acc    : {val_acc:.2f}%")

        # -------------------------------------------------
        # SAVE BEST
        # -------------------------------------------------

        if val_acc > best_val_acc:

            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH
            )

            print("\nBest model saved.")

            early_stopping_counter = 0

        else:

            early_stopping_counter += 1

        # -------------------------------------------------
        # SAVE LAST
        # -------------------------------------------------

        torch.save(
            model.state_dict(),
            LAST_MODEL_PATH
        )

        # -------------------------------------------------
        # EARLY STOPPING
        # -------------------------------------------------

        if early_stopping_counter >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered.")

            break

    print("\n=================================================")
    print("TRAINING COMPLETE")
    print("=================================================")

    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")

# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    main()
