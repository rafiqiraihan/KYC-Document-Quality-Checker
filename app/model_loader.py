from pathlib import Path
import torch
from src.models.model import DocumentQualityClassifier

class ModelLoader:
    """
    Load trained document quality classifier
    and provide inference functionality.
    """

    def __init__(self, checkpoint_path: Path | None = None):
        self.device = torch.device("cpu")

        if checkpoint_path is None:
            project_root = Path(__file__).resolve().parents[1]
            checkpoint_path = project_root / "checkpoints" / "best_model.pth"

        self.checkpoint_path = checkpoint_path

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}"
            )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        self.class_to_idx = checkpoint["class_to_idx"]

        if not isinstance(self.class_to_idx, dict):
            raise ValueError("Invalid class_to_idx format.")

        indices = list(self.class_to_idx.values())

        if (
            len(indices) == 0
            or len(set(indices)) != len(indices)
            or sorted(indices) != list(range(len(indices)))
        ):
            raise ValueError("Invalid class indices in checkpoint.")

        self.idx_to_class = {
            idx: class_name
            for class_name, idx in self.class_to_idx.items()
        }

        # Initialize model architecture
        self.model = DocumentQualityClassifier(
            num_classes=len(self.class_to_idx),
            pretrained=False,
            freeze_backbone=False
        )

        # Load trained weights
        self.model.load_state_dict(checkpoint["model_state_dict"])

        # Set inference mode
        self.model.to(self.device)
        self.model.eval()

    def predict(self, image_tensor: torch.Tensor) -> dict:
        """
        Predict document image quality.

        Args:
            image_tensor:
                Tensor with shape [1, 3, 224, 224].

        Returns:
            Dictonary containing predicted class and confidence.
        """

        # Validate input shape
        if not isinstance(image_tensor, torch.Tensor):
            raise  TypeError("Input must be a torch.Tensor.")

        if image_tensor.shape != (1, 3, 224, 224):
            raise ValueError(
                "Input tensor must have shape [1, 3, 224, 224]."
            )

        if not image_tensor.is_floating_point():
            raise TypeError("Input tensor must have a floating-point dtype.")

        if not torch.isfinite(image_tensor).all():
            raise ValueError("Input tensor contains NaN or infinite values.")

        image_tensor = image_tensor.to(self.device)

        # Perform inference
        with torch.inference_mode():

            logits = self.model(image_tensor)

            probabilities = torch.softmax(logits, dim=1)

            confidence, predicted_idx = torch.max(
                probabilities,
                dim=1
            )

            # Convert predicted index to class name
            predicted_idx = predicted_idx.item()

            predicted_class = self.idx_to_class[predicted_idx]
            confidence = confidence.item()

            return {
                "predicted_class": predicted_class,
                "confidence": confidence
            }