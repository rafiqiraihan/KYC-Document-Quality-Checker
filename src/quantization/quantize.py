from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import torch
from torch.ao.quantization import get_default_qconfig_mapping
from torch.utils.data import DataLoader, Subset
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

from src.data.dataset import create_dataloaders
from src.models.model import DocumentQualityClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pth"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/document_quality_int8.ts"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--calibration-images-per-class", type=int, default=128,
                        help="Deterministic, balanced train examples used for calibration.")
    return parser.parse_args()


def load_float_model(checkpoint_path: Path) -> tuple[torch.nn.Module, dict]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = DocumentQualityClassifier(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def evaluate(model: torch.nn.Module, loader) -> float:
    correct = total = 0
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.numel()
    if total == 0:
        raise ValueError("The evaluation/calibration loader produced no images.")
    return correct / total


def select_quantization_backend() -> str:
    """Pick a static quantization backend actually built into this PyTorch."""
    supported = torch.backends.quantized.supported_engines
    # Prefer the standard x86/fbgemm path; some builds expose oneDNN only.
    for candidate in ("x86", "fbgemm", "onednn"):
        if candidate in supported:
            return candidate
    raise RuntimeError(
        "This PyTorch build has no supported x86 INT8 quantization backend. "
        f"Available backends: {supported}"
    )


def main() -> None:
    args = parse_args()
    if args.calibration_images_per_class < 1:
        raise ValueError("--calibration-images-per-class must be at least 1")

    backend = select_quantization_backend()
    torch.backends.quantized.engine = backend

    train_loader, val_loader, _, class_to_idx = create_dataloaders(batch_size=args.batch_size)
    # Calibration must be repeatable and cover every label. The normal training
    # loader shuffles globally, which can produce very different calibration sets.
    targets = train_loader.dataset.targets
    generator = torch.Generator().manual_seed(17)
    calibration_indices = []
    for class_index in range(len(class_to_idx)):
        class_indices = torch.tensor([i for i, target in enumerate(targets) if target == class_index])
        if class_indices.numel() == 0:
            raise ValueError(f"No training examples found for class index {class_index}.")
        order = torch.randperm(class_indices.numel(), generator=generator)
        chosen = class_indices[order[:args.calibration_images_per_class]]
        calibration_indices.extend(chosen.tolist())
    calibration_loader = DataLoader(
        Subset(train_loader.dataset, calibration_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    float_model, checkpoint = load_float_model(args.checkpoint)
    float_accuracy = evaluate(float_model, val_loader)

    example_inputs = (torch.zeros(1, 3, 224, 224),)
    # Use backend-specific operator configs (including fixed-qparam ops such as
    # sigmoid/hardswish) instead of applying one generic QConfig everywhere.
    qconfig_mapping = get_default_qconfig_mapping(backend)
    prepared_model = prepare_fx(float_model, qconfig_mapping, example_inputs)

    # Calibration runs inference only; it does not update model weights.
    prepared_model.eval()
    with torch.inference_mode():
        for images, _ in calibration_loader:
            prepared_model(images)

    quantized_model = convert_fx(prepared_model).eval()
    quantized_accuracy = evaluate(quantized_model, val_loader)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    traced = torch.jit.trace(quantized_model, example_inputs[0])
    torch.jit.save(traced, str(args.output))

    # Compare deployable model weights, excluding optimizer/training state from
    # the training checkpoint.
    float_buffer = io.BytesIO()
    torch.save(float_model.state_dict(), float_buffer)
    float_size = float_buffer.tell()
    quantized_size = args.output.stat().st_size
    report = {
        "format": "TorchScript",
        "quantization": "post-training static INT8",
        "backend": backend,
        "checkpoint": str(args.checkpoint),
        "artifact": str(args.output),
        "calibration_images": len(calibration_indices),
        "calibration_images_per_class": args.calibration_images_per_class,
        "class_to_idx": class_to_idx,
        "validation_accuracy_fp32": float_accuracy,
        "validation_accuracy_int8": quantized_accuracy,
        "accuracy_delta": quantized_accuracy - float_accuracy,
        "fp32_state_dict_size_bytes": float_size,
        "int8_artifact_size_bytes": quantized_size,
        "size_reduction_percent": 100 * (1 - quantized_size / float_size),
        "source_epoch": checkpoint.get("epoch"),
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nLoad for inference: torch.jit.load(r'{args.output}', map_location='cpu')")


if __name__ == "__main__":
    main()
