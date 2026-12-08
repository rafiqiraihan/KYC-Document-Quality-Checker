import torch
import torch.nn as nn

from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

class DocumentQualityClassifier(nn.Module):
    """
    MobileNetV3-Small for document image quality classification.
    
    Classes:
        0: good
        1: blur
        2: low_light
        3: glare
    """

    def __init__(
            self,
            num_classes: int = 4,
            pretrained: bool = True,
            freeze_backbone: bool = True
    ):
        
        super().__init__()

        # Load MobileNetV3-Small

        weights = (MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)

        self.model = mobilenet_v3_small(weights=weights)

        # Freeze Backbone

        if freeze_backbone:
            for param in self.model.features.parameters():
                param.requires_grad = False

        # Replace Classifier

        in_features = self.model.classifier[3].in_features
        self.model.classifier[3] = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Input:
            x: Tensor [batch_size, 3, 224, 224]

        Output:
            logits: Tensor [batch_size, num_classes]
        """

        return self.model(x)

if __name__ == "__main__":
    model = DocumentQualityClassifier(pretrained=True)

    # Dummy input: 2 RGB images
    dummy_input = torch.randn(2, 3, 224, 224)

    output = model(dummy_input)

    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Output logits:")
    print(output)
