from pathlib import Path

import torch
import torch.nn as nn

from src.data.dataset import create_dataloaders
from src.models.model import DocumentQualityClassifier

# Training Configuration

BATCH_SIZE = 16
LEARNING_RATE = 1e-3
NUM_EPOCHS = 50

PRETRAINED = True
FREEZE_BACKBONE = True

CHECKPOINT_DIR = Path("checkpoints")

# Train one epoch

def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    """
    Train model for one epoch.
    """

    model.train()

    running_loss = 0.0

    for images, labels in dataloader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = loss_fn(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

    average_loss = running_loss / len(dataloader.dataset)

    return average_loss

# Validate one epoch

def validate_one_epoch(model, dataloader, loss_fn, device):
    """
    Evaluate model on validation dataset.
    """

    model.eval()

    running_loss = 0.0

    with torch.inference_mode():
        for images, labels in dataloader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = loss_fn(outputs, labels)

            running_loss += loss.item() * images.size(0)

    average_loss = running_loss / len(dataloader.dataset)

    return average_loss


# Save checkpoint

def save_checkpoint(model, optimizer, epoch, val_loss, class_to_idx):
    """
    Save the best model checkpoint.
    """

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_loss,
        "class_to_idx": class_to_idx
    }

    checkpoint_path = CHECKPOINT_DIR / "best_model.pth"

    torch.save(checkpoint, checkpoint_path)

# Main training pipeline

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")

    train_loader, val_loader, test_loader, class_to_idx = create_dataloaders(batch_size=BATCH_SIZE)

    model = DocumentQualityClassifier(pretrained=PRETRAINED, freeze_backbone=FREEZE_BACKBONE)
    model.to(device)

    loss_fn = nn.CrossEntropyLoss()

    trainable_params = filter(
        lambda p: p.requires_grad,
        model.parameters()
    )

    optimizer = torch.optim.Adam(trainable_params, lr=LEARNING_RATE)

    best_val_loss = float("inf")

    for epoch in range(NUM_EPOCHS):

        print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")

        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss = validate_one_epoch(model, val_loader, loss_fn, device)

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch + 1, val_loss, class_to_idx)
            print(f"Saved new best model (Val Loss: {val_loss:.4f})")


if __name__ == "__main__":
    main()