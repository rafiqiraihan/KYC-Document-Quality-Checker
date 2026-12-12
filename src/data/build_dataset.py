from pathlib import Path
import cv2
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.data.augmentation import (create_blur, create_low_light, create_glare)

# Path Configuration

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "dataset" / "raw"
OUTPUT_DIR = ROOT_DIR / "dataset" / "processed"
IMAGE_EXTENTIONS = {".png", ".jpg", ".jpeg", ".webp"}
CLASSES = ["good", "blur", "low_light", "glare"]

# Augmatation Mapping

AUGMENTATIONS = {
    "good": lambda image: image,
    "blur": create_blur,
    "low_light": create_low_light,
    "glare": create_glare
}

# Collect Image Paths

def get_image_paths():
    
    image_paths = [
        image for image in RAW_DIR.iterdir() if image.is_file() and image.suffix.lower() in IMAGE_EXTENTIONS
    ]

    image_paths = sorted(image_paths)

    return image_paths

# Split Dataset

def split_dataset(image_path):
    train_val, test = train_test_split(image_path, test_size=0.2, random_state=42)
    train, val = train_test_split(train_val, test_size=0.2, random_state=42)

    return {
        "train": train,
        "val": val,
        "test": test
    }

# Create output directories

def creat_directories():
    for split in ["train", "val", "test"]:
        for class_name in CLASSES:
            directory = OUTPUT_DIR / split / class_name
            directory.mkdir(parents=True, exist_ok=True)

# Generate Augmented Dataset

def generate_dataset(splits):
    
    creat_directories()

    for split_name, image_paths in splits.items():
        print(f"\nProcessing {split_name}: {len(image_paths)} images")
        for image_path in tqdm(image_paths):
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Cannot read image: {image_path}")

            for class_name, augmentation in AUGMENTATIONS.items():
                augmented_image = augmentation(image)
                output_path = OUTPUT_DIR / split_name / class_name / image_path.name

                success = cv2.imwrite(str(output_path), augmented_image)

                if not success:
                    raise IOError(f"Failed to save: {output_path}")

# Main Execution
def main():

    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Folder not found: {RAW_DIR}")

    image_paths = get_image_paths()

    print("Original images:", len(image_paths))

    if len(image_paths) < 10:
        raise ValueError("Not enough images!")

    splits = split_dataset(image_paths)

    print("\nSplit distribution:")

    for split_name, paths in splits.items():
        print(f"{split_name}: {len(paths)}")

    generate_dataset(splits)

    print("\nDataset generation completed!")


if __name__ == "__main__":
    main()
