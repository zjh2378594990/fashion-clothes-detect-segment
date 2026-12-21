"""Thin wrappers around the three pretrained models used in the demo."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)
from torchvision.transforms import functional as TF

from .labels import FASHION_DETECTION_CLASSES

SEGFORMER_MODEL_ID = "mattmdjaga/segformer_b2_clothes"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resolve_device(requested: str = "auto") -> torch.device:
    """Return the device requested by the user, with an auto fallback."""
    requested = requested.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA is unavailable; falling back to CPU.")
        return torch.device("cpu")
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {requested!r}")
    return torch.device(requested)


@dataclass
class DetectionResult:
    label: str
    score: float
    box: list[float]


class DetectionModel:
    """Faster R-CNN with COCO weights, filtered to fashion-relevant classes."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        self.model = fasterrcnn_resnet50_fpn(weights=weights).to(device).eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image, threshold: float = 0.5) -> list[DetectionResult]:
        tensor = TF.to_tensor(image).to(self.device)
        output = self.model([tensor])[0]
        results: list[DetectionResult] = []
        for box, label, score in zip(
            output["boxes"].detach().cpu(),
            output["labels"].detach().cpu(),
            output["scores"].detach().cpu(),
        ):
            class_id = int(label.item())
            confidence = float(score.item())
            if confidence < threshold or class_id not in FASHION_DETECTION_CLASSES:
                continue
            results.append(
                DetectionResult(
                    label=FASHION_DETECTION_CLASSES[class_id],
                    score=confidence,
                    box=[float(v) for v in box.tolist()],
                )
            )
        results.sort(key=lambda item: item.score, reverse=True)
        return results


class DeepLabModel:
    """torchvision DeepLabV3 with COCO weights and 21 VOC-style labels."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
        self.model = deeplabv3_resnet50(weights=weights).to(device).eval()
        self.categories = list(weights.meta["categories"])
        self.person_id = self.categories.index("person")

    @torch.inference_mode()
    def predict(self, image: Image.Image, max_side: int = 1024) -> torch.Tensor:
        """Return a full-resolution class-index map.

        The image is resized with its aspect ratio preserved.  The logits are
        reduced to a class map before being resized back, which keeps CPU
        memory low while keeping the mask aligned with the source image.
        """
        original_size = image.size
        resized = image
        if max(image.size) > max_side:
            scale = max_side / max(image.size)
            resized = image.resize(
                (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
        tensor = TF.to_tensor(resized).to(self.device)
        tensor = TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0)
        logits = self.model(tensor)["out"]
        small_mask = logits.argmax(dim=1).to(torch.uint8)
        mask = torch.nn.functional.interpolate(
            small_mask.unsqueeze(1).float(),
            size=(original_size[1], original_size[0]),
            mode="nearest",
        ).squeeze(1).squeeze(0)
        return mask.to(torch.uint8).cpu()


class SegFormerModel:
    """Clothes-specific SegFormer fine-tuned on the ATR human-parsing set."""

    def __init__(self, device: torch.device) -> None:
        from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

        self.device = device
        self.processor = SegformerImageProcessor.from_pretrained(SEGFORMER_MODEL_ID)
        self.model = (
            AutoModelForSemanticSegmentation.from_pretrained(SEGFORMER_MODEL_ID)
            .to(device)
            .eval()
        )

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> torch.Tensor:
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        logits = self.model(pixel_values=pixel_values).logits
        logits = torch.nn.functional.interpolate(
            logits,
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False,
        )
        mask = logits.argmax(dim=1)[0].to(torch.uint8)
        return mask.cpu()


def load_models(mode: str, device: torch.device) -> dict[str, object]:
    """Load every model required by the selected mode.

    The SegFormer import is lazy so that ``--mode baseline`` still works in
    environments where transformers is not installed.
    """
    models: dict[str, object] = {}
    models["detection"] = DetectionModel(device)
    models["deeplab"] = DeepLabModel(device)
    if mode == "full":
        try:
            models["segformer"] = SegFormerModel(device)
        except ImportError as exc:
            raise RuntimeError(
                "Full mode needs the 'transformers' package. "
                "Install it with: pip install 'transformers>=4.40,<5'"
            ) from exc
    return models


def timed(func, *args, **kwargs):
    """Call a function and return (result, elapsed_seconds)."""
    start = time.perf_counter()
    result = func(*args, **kwargs)
    return result, time.perf_counter() - start
