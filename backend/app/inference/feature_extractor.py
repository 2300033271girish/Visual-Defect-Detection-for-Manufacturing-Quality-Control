import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from PIL import Image
from typing import Tuple, Dict

class FeatureExtractor:
    """
    Extracts concatenated, spatially-aligned feature embeddings from intermediate layers
    (layer2 and layer3) of a pretrained ResNet50 backbone.
    """
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        # Load ResNet50 with default ImageNet weights
        weights = models.ResNet50_Weights.DEFAULT
        self.backbone = models.resnet50(weights=weights).to(self.device)
        self.backbone.eval()

        # Hooks to capture intermediate activations
        self.features: Dict[str, torch.Tensor] = {}
        self._register_hooks()

        # Standard ImageNet preprocessing transform
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def _register_hooks(self):
        def get_activation(name):
            def hook(module, input, output):
                self.features[name] = output
            return hook

        self.backbone.layer2.register_forward_hook(get_activation("layer2"))
        self.backbone.layer3.register_forward_hook(get_activation("layer3"))

    def preprocess(self, pil_img: Image.Image) -> torch.Tensor:
        """Preprocesses PIL image to normalized tensor batch [1, 3, 224, 224]."""
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        return tensor

    @torch.no_grad()
    def extract_features(self, input_tensor: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Extracts and aligns features from layer2 and layer3.
        
        Returns:
            patch_embeddings: [N_patches, C_concatenated] tensor, e.g. [784, 1536] for 224x224 input.
            spatial_grid: (H_grid, W_grid), e.g. (28, 28).
        """
        self.features.clear()
        _ = self.backbone(input_tensor)

        feat_layer2 = self.features["layer2"] # Shape: [1, 512, 28, 28]
        feat_layer3 = self.features["layer3"] # Shape: [1, 1024, 14, 14]

        # Spatially align layer3 to layer2 resolution via bilinear interpolation
        target_size = (feat_layer2.shape[2], feat_layer2.shape[3]) # (28, 28)
        feat_layer3_aligned = F.interpolate(
            feat_layer3,
            size=target_size,
            mode="bilinear",
            align_corners=False
        )

        # Concatenate features along channel dimension: [1, 1536, 28, 28]
        concat_features = torch.cat([feat_layer2, feat_layer3_aligned], dim=1)

        # Reshape to patch embeddings: [1536, 28*28] -> transpose to [784, 1536]
        _, channels, height, width = concat_features.shape
        patch_embeddings = concat_features.squeeze(0).permute(1, 2, 0).reshape(-1, channels)

        # Apply L2 normalization across channel dimension
        patch_embeddings = F.normalize(patch_embeddings, p=2, dim=1)

        return patch_embeddings, (height, width)
