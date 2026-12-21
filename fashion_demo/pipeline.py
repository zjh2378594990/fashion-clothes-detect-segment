"""Image processing pipeline and run-level summary handling."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .labels import DISPLAY_GROUPS, GARMENT_IDS, SEGFORMER_LABELS
from .models import timed
from .visualization import (
    add_footer,
    make_baseline,
    make_combined,
    make_detection_detail,
    make_panel,
    make_parsing_detail,
    overlay_person,
    save_jpeg,
)


@dataclass
class ImageRecord:
    image: str
    style: str
    detection_total: int
    persons: int
    accessories: list[str]
    deeplab_person_ratio: float
    segformer_foreground_ratio: float | None
    garment_ratio: float | None
    foreground_iou: float | None
    garment_classes: list[dict[str, float]] | None
    timings: dict[str, float]
    detections: list[dict[str, object]]


def load_image(path: Path, max_side: int = 1600) -> Image.Image:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max(image.size) > max_side:
        scale = max_side / max(image.size)
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return image


def _person_mask(deeplab_mask: torch.Tensor, person_id: int) -> np.ndarray:
    return (deeplab_mask.numpy() == person_id).astype(bool)


def _class_ratios(mask: np.ndarray) -> tuple[dict[str, int], dict[str, float]]:
    counts = np.bincount(mask.ravel(), minlength=len(SEGFORMER_LABELS))
    total = mask.size
    pixels = {
        SEGFORMER_LABELS[i]: int(counts[i])
        for i in range(len(SEGFORMER_LABELS))
    }
    ratios = {
        SEGFORMER_LABELS[i]: float(counts[i]) / total
        for i in range(len(SEGFORMER_LABELS))
    }
    return pixels, ratios


def _garment_class_ratios(mask: np.ndarray, total: int) -> list[dict[str, float]]:
    counts = np.bincount(mask.ravel(), minlength=len(SEGFORMER_LABELS))
    rows: list[dict[str, float]] = []
    for name, ids in DISPLAY_GROUPS.items():
        count = int(sum(int(counts[i]) for i in ids))
        ratio = count / total
        if ratio >= 0.004:
            rows.append({"name": name, "ratio": round(ratio, 4)})
    rows.sort(key=lambda item: item["ratio"], reverse=True)
    return rows


def _iou(binary_a: np.ndarray, binary_b: np.ndarray) -> float:
    intersection = np.logical_and(binary_a, binary_b).sum()
    union = np.logical_or(binary_a, binary_b).sum()
    return float(intersection / union) if union else 0.0


def process_image(
    image_path: Path,
    output_dir: Path,
    models: dict[str, object],
    mode: str,
    threshold: float,
    details: bool,
    style: str = "未分类",
) -> ImageRecord:
    output_dir = Path(output_dir)
    combined_dir = output_dir / "combined"
    baseline_dir = output_dir / "baseline"
    selected_dir = output_dir / "selected"
    for folder in (combined_dir, baseline_dir, selected_dir):
        folder.mkdir(parents=True, exist_ok=True)

    image = load_image(image_path)
    detection_model = models["detection"]
    deeplab_model = models["deeplab"]
    segformer_model = models.get("segformer")

    detections, t_detection = timed(detection_model.predict, image, threshold)
    deeplab_mask, t_deeplab = timed(deeplab_model.predict, image)
    person = _person_mask(deeplab_mask, deeplab_model.person_id)
    person_ratio = float(person.mean())

    seg_mask: np.ndarray | None = None
    t_segformer = 0.0
    pixel_counts: dict[str, int] | None = None
    ratios: dict[str, float] | None = None
    garment_ratio: float | None = None
    foreground_ratio: float | None = None
    foreground_iou: float | None = None
    garment_classes: list[dict[str, float]] | None = None

    if mode == "full" and segformer_model is not None:
        seg_tensor, t_segformer = timed(segformer_model.predict, image)
        seg_mask = seg_tensor.numpy()
        pixel_counts, ratios = _class_ratios(seg_mask)
        garment_ratio = float(sum(pixel_counts[name] for name in pixel_counts if SEGFORMER_LABELS.index(name) in GARMENT_IDS) / seg_mask.size)
        foreground_ratio = float((seg_mask != 0).mean())
        foreground_iou = _iou(person, seg_mask != 0)
        garment_classes = _garment_class_ratios(seg_mask, seg_mask.size)

    baseline = make_baseline(image, person, detections, person_ratio)
    save_jpeg(baseline, baseline_dir / f"{image_path.stem}_baseline.jpg")

    if seg_mask is not None:
        combined = make_combined(image, seg_mask, detections)
        save_jpeg(combined, combined_dir / f"{image_path.stem}_combined.jpg")
    else:
        combined = baseline

    if details:
        detection_detail = make_detection_detail(image, detections)
        detection_detail.save(selected_dir / f"{image_path.stem}_detection.png")
        deeplab_detail = add_footer(
            overlay_person(image, person, alpha=0.42),
            [("DEEPLABV3", [((45, 140, 160), f"person mask ({person_ratio * 100:.1f}% of pixels)")])],
        )
        deeplab_detail.save(selected_dir / f"{image_path.stem}_deeplab.png")
        if seg_mask is not None:
            parsing_detail = make_parsing_detail(image, seg_mask, include_body=True)
            parsing_detail.save(selected_dir / f"{image_path.stem}_parsing.png")
        make_panel(
            image,
            detection_detail,
            baseline,
            combined,
            selected_dir / f"{image_path.stem}_panel.jpg",
        )

    accessories = [d.label for d in detections if d.label != "person"]
    persons = sum(1 for d in detections if d.label == "person")
    detections_payload = [asdict(d) for d in detections]
    total_time = t_detection + t_deeplab + t_segformer
    record = ImageRecord(
        image=image_path.name,
        style=style,
        detection_total=len(detections),
        persons=persons,
        accessories=accessories,
        deeplab_person_ratio=round(person_ratio, 4),
        segformer_foreground_ratio=None if foreground_ratio is None else round(foreground_ratio, 4),
        garment_ratio=None if garment_ratio is None else round(garment_ratio, 4),
        foreground_iou=None if foreground_iou is None else round(foreground_iou, 4),
        garment_classes=garment_classes,
        timings={
            "detection_s": round(t_detection, 2),
            "deeplab_s": round(t_deeplab, 2),
            "segformer_s": round(t_segformer, 2),
            "total_s": round(total_time, 2),
        },
        detections=detections_payload,
    )
    # Avoid storing millions of zero-valued class pixels in the JSON output.
    del pixel_counts, ratios
    return record


def merge_summary(output_dir: Path, record: ImageRecord) -> list[dict[str, object]]:
    """Merge one record into summary.json without losing earlier records."""
    output_dir = Path(output_dir)
    summary_path = output_dir / "summary.json"
    records: dict[str, dict[str, object]] = {}
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            for item in existing:
                if isinstance(item, dict) and item.get("image"):
                    records[str(item["image"])] = item
        except (json.JSONDecodeError, OSError):
            records = {}
    records[record.image] = asdict(record)
    ordered = [records[name] for name in sorted(records)]
    summary_path.write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_csv(output_dir / "summary.csv", ordered)
    return ordered


def _write_csv(path: Path, records: list[dict[str, object]]) -> None:
    columns = [
        "image",
        "style",
        "detection_total",
        "persons",
        "accessories",
        "deeplab_person_ratio",
        "segformer_foreground_ratio",
        "garment_ratio",
        "foreground_iou",
        "garment_classes",
        "total_s",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            row = {column: record.get(column, "") for column in columns}
            row["accessories"] = " / ".join(record.get("accessories", []))
            classes = record.get("garment_classes") or []
            row["garment_classes"] = " / ".join(
                f"{item['name']} {item['ratio'] * 100:.1f}%" for item in classes[:5]
            )
            row["total_s"] = (record.get("timings") or {}).get("total_s", "")
            writer.writerow(row)
