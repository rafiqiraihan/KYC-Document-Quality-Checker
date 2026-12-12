
from __future__ import annotations

import json
import time
import argparse
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score

from src.data.dataset import create_dataloaders
from src.models.model import DocumentQualityClassifier


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best_model.pth"),
    )
    parser.add_argument(
        "--int8-model",
        type=Path,
        default=Path("checkpoints/document_quality_int8.ts"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/benchmark_results.json"),
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    return parser.parse_args()


def load_fp32_model(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = DocumentQualityClassifier(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def load_int8_model(model_path):
    return torch.jit.load(
        str(model_path),
        map_location="cpu",
    ).eval()


def evaluate_model(model, loader):
    y_true = []
    y_pred = []

    model.eval()

    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.tolist())
            y_pred.extend(predictions.tolist())

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
    }


def benchmark_latency(model, loader, warmup, repeats):
    images, _ = next(iter(loader))
    images = images[:1]

    model.eval()

    with torch.inference_mode():
        for _ in range(warmup):
            model(images)

        measurements = []

        for _ in range(repeats):
            start = time.perf_counter()

            for _ in range(100):
                model(images)

            elapsed = time.perf_counter() - start
            measurements.append(elapsed / 100)

    latency = sum(measurements) / len(measurements)

    return {
        "latency_ms": latency * 1000,
        "throughput_images_per_second": 1 / latency,
    }


def model_size(path):
    return path.stat().st_size / (1024 ** 2)


def main():
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)

    if not args.int8_model.exists():
        raise FileNotFoundError(args.int8_model)

    # CPU inference untuk kedua model.
    torch.set_num_threads(1)

    _, _, test_loader, class_to_idx = create_dataloaders(
        batch_size=args.batch_size
    )

    fp32_model = load_fp32_model(args.checkpoint)
    int8_model = load_int8_model(args.int8_model)

    fp32_artifact = args.output.parent / "document_quality_fp32.ts"

    example_input = torch.zeros(1, 3, 224, 224)

    traced_fp32 = torch.jit.trace(fp32_model, example_input)
    torch.jit.save(traced_fp32, str(fp32_artifact))

    results = {}

    for name, model in [
        ("FP32", fp32_model),
        ("INT8", int8_model),
    ]:
        print(f"Benchmarking {name}...")

        metrics = evaluate_model(model, test_loader)

        latency = benchmark_latency(
            model,
            test_loader,
            args.warmup,
            args.repeats,
        )

        results[name] = {
            **metrics,
            **latency,
        }

    results["metadata"] = {
        "device": "CPU",
        "batch_size": args.batch_size,
        "test_images": len(test_loader.dataset),
        "class_to_idx": class_to_idx,
        "fp32_model_size_mb": model_size(fp32_artifact),
        "int8_model_size_mb": model_size(args.int8_model),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
