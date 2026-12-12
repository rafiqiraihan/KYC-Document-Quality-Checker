from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets
import matplotlib.pyplot as plt

from src.data.transforms import get_transform, MEAN, STD

def create_dataloaders(
        data_dir=None,
        batch_size: int = None,
        num_workers: int = 0
):
    """
    Create DataLoaders for train, validation, and test.

    Returns:
        train_loader
        val_loader
        test_loader
        class_to_idx
    """

    if data_dir is None:
        project_root = Path(__file__).resolve().parents[2]
        data_dir = project_root / "dataset" / "processed"
    else:
        data_dir = Path(data_dir)

    transform = get_transform()

    train_dataset = datasets.ImageFolder(
        root=data_dir / "train",
        transform=transform
    )

    val_dataset = datasets.ImageFolder(
        root=data_dir / "val",
        transform=transform
    )

    test_dataset = datasets.ImageFolder(
        root=data_dir / "test",
        transform=transform
    )

    if not (train_dataset.class_to_idx == val_dataset.class_to_idx == test_dataset.class_to_idx):
        raise ValueError("The 'class_to_idx' mapping is not same across the train, val, and test datasets!")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available()
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        train_dataset.class_to_idx
    )

def visualize_batch(images, labels, class_to_idx):
    """
    Visualize 4 images from a batch.
    """

    # Balik mapping: index -> class name
    idx_to_class = {
        index: class_name
        for class_name, index in class_to_idx.items()
    }

    fig, axes = plt.subplots(1, 4, figsize=(14, 5))

    for i in range(4):
        image = images[i].clone()

        for channel, mean, std in zip(image, MEAN, STD):
            channel.mul_(std).add_(mean)

        image = image.permute(1, 2, 0)

        image = image.clamp(0, 1)

        axes[i].imshow(image)
        axes[i].set_title(idx_to_class[labels[i].item()])
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()

# Sanity Check

if __name__ == "__main__":

    train_loader, val_loader, test_loader, class_to_idx = (
        create_dataloaders()
    )
    print("Class mapping:", class_to_idx)

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Test batches:", len(test_loader))

    images, labels = next(iter(train_loader))

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Labels:", labels)

    print("CUDA available:", torch.cuda.is_available())

    visualize_batch(images, labels, class_to_idx)