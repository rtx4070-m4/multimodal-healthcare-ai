"""
Computer Vision Medical Diagnosis Module
Supports: ResNet50, EfficientNet-B4, Vision Transformer
Tasks: Tumor detection, lesion segmentation, anomaly detection
Includes Grad-CAM visualization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import timm
from torchvision import transforms, models
import mlflow
from loguru import logger


class MedicalImageClassifier(nn.Module):
    """
    Medical image classification network with configurable backbone.
    Supports ResNet50, EfficientNet-B4, and Vision Transformer.
    """

    SUPPORTED_BACKBONES = {
        "resnet50": "resnet50",
        "efficientnet_b4": "efficientnet_b4",
        "vit": "vit_base_patch16_224",
        "densenet121": "densenet121",
        "convnext": "convnext_base",
    }

    def __init__(
        self,
        backbone: str = "resnet50",
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.5,
        task: str = "tumor_detection",
    ):
        super().__init__()
        self.backbone_name = backbone
        self.num_classes = num_classes
        self.task = task

        # Load backbone via timm
        timm_name = self.SUPPORTED_BACKBONES.get(backbone, backbone)
        self.backbone = timm.create_model(
            timm_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classifier head
        )

        # Get feature dimension
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            features = self.backbone(dummy)
            feature_dim = features.shape[-1]

        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(128, num_classes),
        )

        # Feature map hook storage (for Grad-CAM)
        self.feature_maps = None
        self.gradients = None
        self._register_hooks()

        logger.info(f"Initialized {backbone} for {task} with {num_classes} classes")

    def _register_hooks(self):
        """Register forward/backward hooks for Grad-CAM."""
        def forward_hook(module, input, output):
            self.feature_maps = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        # Get the last conv layer
        if hasattr(self.backbone, 'layer4'):
            target_layer = self.backbone.layer4[-1]
        elif hasattr(self.backbone, 'blocks'):
            target_layer = self.backbone.blocks[-1]
        else:
            target_layer = list(self.backbone.children())[-2]

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature embeddings without classification head."""
        with torch.no_grad():
            return self.backbone(x)


class MedicalImageSegmentation(nn.Module):
    """
    U-Net style segmentation network for lesion segmentation.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 1, features: List[int] = None):
        super().__init__()
        features = features or [64, 128, 256, 512]

        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)

        # Encoder
        for feature in features:
            self.encoder.append(self._double_conv(in_channels, feature))
            in_channels = feature

        # Bottleneck
        self.bottleneck = self._double_conv(features[-1], features[-1] * 2)

        # Decoder
        for feature in reversed(features):
            self.decoder.append(nn.ConvTranspose2d(feature * 2, feature, 2, 2))
            self.decoder.append(self._double_conv(feature * 2, feature))

        self.final_conv = nn.Conv2d(features[0], out_channels, 1)

    def _double_conv(self, in_c: int, out_c: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_connections = []

        # Encoder path
        for enc in self.encoder:
            x = enc(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        # Decoder path
        for i in range(0, len(self.decoder), 2):
            x = self.decoder[i](x)
            skip = skip_connections[i // 2]

            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])

            x = torch.cat([skip, x], dim=1)
            x = self.decoder[i + 1](x)

        return torch.sigmoid(self.final_conv(x))


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for CNN interpretability.
    Generates heatmaps showing which image regions influenced the prediction.
    """

    def __init__(self, model: MedicalImageClassifier):
        self.model = model

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for input image.

        Args:
            input_tensor: Image tensor [1, C, H, W]
            target_class: Target class index (None = use predicted class)

        Returns:
            Heatmap as numpy array [H, W] normalized to [0, 1]
        """
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass for target class
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        # Get feature maps and gradients
        feature_maps = self.model.feature_maps
        gradients = self.model.gradients

        if feature_maps is None or gradients is None:
            logger.warning("No feature maps/gradients found. Check hook registration.")
            return np.zeros((224, 224))

        # Pool gradients
        pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])

        # Weight feature maps
        for i in range(min(feature_maps.shape[1], pooled_gradients.shape[0])):
            feature_maps[:, i, :, :] *= pooled_gradients[i]

        # Generate heatmap
        heatmap = torch.mean(feature_maps, dim=1).squeeze()
        heatmap = F.relu(heatmap)

        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap.detach().cpu().numpy()

    def overlay_heatmap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """Overlay heatmap on original image."""
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), colormap
        )

        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        superimposed = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
        return superimposed


class MedicalImagePreprocessor:
    """Preprocessing pipeline for medical images (MRI, CT, X-ray)."""

    MODALITY_PRESETS = {
        "xray": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "size": (224, 224),
        },
        "mri": {
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
            "size": (224, 224),
        },
        "ct": {
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
            "size": (224, 224),
        },
    }

    def __init__(self, modality: str = "xray", augment: bool = False):
        preset = self.MODALITY_PRESETS.get(modality, self.MODALITY_PRESETS["xray"])

        base_transforms = [
            transforms.Resize(preset["size"]),
            transforms.ToTensor(),
            transforms.Normalize(mean=preset["mean"], std=preset["std"]),
        ]

        aug_transforms = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]

        if augment:
            self.transform = transforms.Compose(aug_transforms + base_transforms)
        else:
            self.transform = transforms.Compose(base_transforms)

    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """Load and preprocess image from file path."""
        from PIL import Image
        image = Image.open(image_path).convert("RGB")
        return self.transform(image).unsqueeze(0)

    def preprocess_array(self, image_array: np.ndarray) -> torch.Tensor:
        """Preprocess numpy array image."""
        from PIL import Image
        if image_array.dtype != np.uint8:
            image_array = (image_array * 255).astype(np.uint8)
        image = Image.fromarray(image_array).convert("RGB")
        return self.transform(image).unsqueeze(0)


class MedicalImageDiagnosticSystem:
    """
    High-level diagnostic interface combining classification, segmentation,
    and explainability into a single pipeline.
    """

    TUMOR_CLASSES = ["no_tumor", "benign", "malignant"]
    LESION_CLASSES = ["normal", "lesion_present"]
    ANOMALY_CLASSES = ["normal", "abnormal"]

    def __init__(
        self,
        classifier_path: str,
        segmentation_path: Optional[str] = None,
        backbone: str = "resnet50",
        task: str = "tumor_detection",
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.task = task
        self.preprocessor = MedicalImagePreprocessor()

        # Initialize classifier
        num_classes = len(self.TUMOR_CLASSES) if task == "tumor_detection" else 2
        self.classifier = MedicalImageClassifier(
            backbone=backbone, num_classes=num_classes, task=task
        )

        try:
            state = torch.load(classifier_path, map_location=self.device)
            self.classifier.load_state_dict(
                state.get("model_state_dict", state)
            )
            logger.info(f"Loaded classifier from {classifier_path}")
        except FileNotFoundError:
            logger.warning(f"No classifier checkpoint at {classifier_path}")

        self.classifier.to(self.device)
        self.classifier.eval()

        # Initialize segmentation model (optional)
        self.segmentation = None
        if segmentation_path:
            self.segmentation = MedicalImageSegmentation()
            try:
                state = torch.load(segmentation_path, map_location=self.device)
                self.segmentation.load_state_dict(
                    state.get("model_state_dict", state)
                )
                self.segmentation.to(self.device)
                self.segmentation.eval()
            except FileNotFoundError:
                logger.warning(f"No segmentation checkpoint at {segmentation_path}")

        self.gradcam = GradCAM(self.classifier)

    def analyze_image(
        self,
        image_input: Union[str, np.ndarray],
        generate_heatmap: bool = True,
        generate_segmentation: bool = False,
    ) -> Dict:
        """
        Complete analysis of a medical image.

        Returns classification, confidence, Grad-CAM heatmap, and optional segmentation.
        """
        # Preprocess
        if isinstance(image_input, str):
            image_tensor = self.preprocessor.preprocess_image(image_input)
            original_image = cv2.imread(image_input)
        else:
            image_tensor = self.preprocessor.preprocess_array(image_input)
            original_image = image_input

        image_tensor = image_tensor.to(self.device)

        # Classification
        with torch.no_grad():
            logits = self.classifier(image_tensor)
            probs = torch.softmax(logits, dim=-1)[0]
            pred_class = probs.argmax().item()

        class_labels = self.TUMOR_CLASSES if self.task == "tumor_detection" else self.ANOMALY_CLASSES

        result = {
            "task": self.task,
            "predicted_class": class_labels[pred_class] if pred_class < len(class_labels) else str(pred_class),
            "predicted_index": pred_class,
            "confidence": round(probs[pred_class].item(), 4),
            "class_probabilities": {
                label: round(probs[i].item(), 4)
                for i, label in enumerate(class_labels)
                if i < len(probs)
            },
        }

        # Grad-CAM visualization
        if generate_heatmap and original_image is not None:
            try:
                heatmap = self.gradcam.generate_heatmap(image_tensor, pred_class)
                overlaid = self.gradcam.overlay_heatmap(original_image, heatmap)
                result["gradcam_heatmap"] = heatmap.tolist()
                result["has_visualization"] = True
            except Exception as e:
                logger.warning(f"Grad-CAM failed: {e}")
                result["has_visualization"] = False

        # Segmentation mask
        if generate_segmentation and self.segmentation is not None:
            with torch.no_grad():
                seg_mask = self.segmentation(image_tensor)
                result["segmentation_mask"] = seg_mask.squeeze().cpu().numpy().tolist()

        return result

    def batch_analyze(
        self,
        image_paths: List[str],
        batch_size: int = 8,
    ) -> List[Dict]:
        """Analyze multiple images."""
        results = []
        for path in image_paths:
            try:
                result = self.analyze_image(path)
                result["image_path"] = path
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to analyze {path}: {e}")
                results.append({"image_path": path, "error": str(e)})
        return results
