
import hashlib
from pathlib import Path
from collections import defaultdict


ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT_DIR / "dataset" / "raw"
PROCESSED_DIR = ROOT_DIR / "dataset" / "processed"

SPLITS = ["train", "val", "test"]
CLASSES = ["blur", "glare", "good", "low_light"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def calculate_sha256(image_path):
    """Calculate SHA256 hash of an image file."""

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def get_image_files(directory):
    """Get image files from a directory."""

    if not directory.exists():
        return []

    return [
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def audit_raw_duplicates():
    """Find exact duplicate images in the raw dataset."""

    hash_to_files = defaultdict(list)

    image_files = get_image_files(RAW_DIR)

    for image_path in image_files:
        file_hash = calculate_sha256(image_path)
        hash_to_files[file_hash].append(image_path.name)

    duplicates = {
        file_hash: filenames
        for file_hash, filenames in hash_to_files.items()
        if len(filenames) > 1
    }

    print("\n=== RAW DATASET DUPLICATE AUDIT ===")
    print(f"Total original images: {len(image_files)}")
    print(f"Duplicate groups: {len(duplicates)}")

    if duplicates:
        for filenames in duplicates.values():
            print("Duplicate files:", filenames)
    else:
        print("No exact duplicate images found.")


def audit_split_leakage():
    """Check whether source filenames appear across multiple splits."""

    split_files = {}

    for split in SPLITS:
        filenames = set()

        for class_name in CLASSES:
            class_dir = PROCESSED_DIR / split / class_name

            for image_path in get_image_files(class_dir):
                filenames.add(image_path.name)

        split_files[split] = filenames

    print("\n=== CROSS-SPLIT LEAKAGE AUDIT ===")

    leakage_found = False

    for i, split_a in enumerate(SPLITS):
        for split_b in SPLITS[i + 1:]:
            overlap = split_files[split_a] & split_files[split_b]

            if overlap:
                leakage_found = True
                print(f"\n{split_a} vs {split_b}:")
                print(f"Overlapping source files: {sorted(overlap)}")

    if not leakage_found:
        print("No overlapping source filenames found.")

    print("\nImages per split:")

    for split, filenames in split_files.items():
        print(f"{split}: {len(filenames)} unique source filenames")


def main():
    audit_raw_duplicates()
    audit_split_leakage()


if __name__ == "__main__":
    main()
