from pathlib import Path
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from src.data.dataset import create_dataloaders
from src.models.model import DocumentQualityClassifier

# Configuration

BATCH_SIZE = 16

CHECKPOINT_PATH = Path("checkpoints") / "best_model.pth"

# Load Checkpoint

def load_checkpoint(model, checkpoint_path, device):
    """
    Load trained model weights from checkpoint.
    """

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    return checkpoint

# Run inference

def predict(model, dataloader, device):
    """
    Generate predictions and collect ground truth labels.
    """

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.inference_mode():

        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)

            preds = torch.argmax(outputs,  dim=1)

            all_predictions.append(preds.cpu())
            all_labels.append(labels.cpu())

    all_predictions = torch.cat(all_predictions, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    return all_predictions, all_labels

# Calculate metrics

def calculate_metrics(y_true, y_pred):
    """
    Calculate classification metrics.
    """

    accuracy = accuracy_score(y_true, y_pred)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    metrics = {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1
    }

    return metrics

# Plot confusion matrix

def plot_confusion_matrix(y_true, y_pred, class_name):
    """
    Visualize classification performance.
    """

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_name)
    disp.plot(ax=ax, cmap="Blues", colorbar=True)

    ax.set_title("Confusion Matrix", fontsize=14, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)

    plt.tight_layout()
    plt.show()

    return fig, ax

# Main evaluation pipeline

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    # Load dataset

    _, _, test_loader, class_to_idx = create_dataloaders(batch_size=BATCH_SIZE)

    # Inialize model
    model = DocumentQualityClassifier(pretrained=False, freeze_backbone=True)

    model.to(device)

    # Load checkpoint
    checkpoint = load_checkpoint(model, CHECKPOINT_PATH, device)

    checkpoint_class_to_idx = checkpoint.get("class_to_idx")
    if checkpoint_class_to_idx is None:
        raise KeyError("Checkpoint does not contain 'class_to_idx'.")
    if checkpoint_class_to_idx != class_to_idx:
        raise ValueError(
            f"Class mapping mismatch between checkpoint ({checkpoint_class_to_idx})"
            f"and test dataloader ({class_to_idx})."
        )

    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Validation loss: {checkpoint['val_loss']:.4f}")

    # Generate predictions
    y_pred, y_true = predict(
        model,
        test_loader,
        device
    )

    # Find misclassified glare images

    glare_idx = class_to_idx["glare"]
    good_idx = class_to_idx["good"]

    # Find indices where actual = glare and prediction = good
    wrong_indices = torch.where(
        (y_true == glare_idx) & (y_pred == good_idx)
    )[0]

    print("\nMisclassified Images:")

    for idx in wrong_indices.tolist():

        image_path, actual_label = test_loader.dataset.samples[idx]

        print(f"Image: {image_path}")

    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred)

    print("\nEvaluation Results")

    for metrics_name, value in metrics.items():
        formatted_name = metrics_name.replace("_", " ").title()
        print(f"{formatted_name}: {value:.4f}")

    # Prepare class name in correct index order
    idx_to_class = {
        index: class_name
        for class_name, index in class_to_idx.items()
    }

    class_names = [
        idx_to_class[index]
        for index in range(len(idx_to_class))
    ]

    # Plot confusion matrix
    plot_confusion_matrix(
        y_true,
        y_pred,
        class_names
    )

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2, 3],
            target_names=class_names,
            zero_division=0,
            digits=4
        )
    )


if __name__ == "__main__":
    main()