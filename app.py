"""Command-line demo: fashion image -> detection + clothing parsing.

Examples
--------
Batch all example images::

    python app.py

Single image with all intermediate results::

    python app.py --input examples/S01.jpg --details

PPT baseline only::

    python app.py --input examples/S01.jpg --mode baseline
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from fashion_demo.models import load_models, resolve_device
from fashion_demo.pipeline import merge_summary, process_image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fashion image detection and clothing parsing demo."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("examples"),
        help="Single image or directory (default: examples).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="Output directory (default: results).",
    )
    parser.add_argument(
        "--mode",
        choices=("full", "baseline"),
        default="full",
        help="full = Faster R-CNN + DeepLabV3 + SegFormer; baseline = no SegFormer.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Faster R-CNN confidence threshold (default: 0.5).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--details",
        action="store_true",
        help="Also save detection, DeepLabV3, parsing and 2x2 panel images.",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=1600,
        help="Longest image side fed to the models (default: 1600).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on the number of images (useful for a quick check).",
    )
    return parser.parse_args()


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            path
            for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    raise FileNotFoundError(f"Input does not exist: {input_path}")


def load_style_map(input_path: Path) -> dict[str, str]:
    """Read an optional metadata.csv next to the input images."""
    directory = input_path if input_path.is_dir() else input_path.parent
    metadata_path = directory / "metadata.csv"
    if not metadata_path.exists():
        return {}
    style: dict[str, str] = {}
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            name = (row.get("file") or row.get("filename") or "").strip()
            if name:
                style[name] = (row.get("style") or "未分类").strip()
    return style


def main() -> None:
    args = parse_args()
    images = collect_images(args.input)
    if args.limit is not None:
        images = images[: max(0, args.limit)]
    if not images:
        raise SystemExit(f"No images found in: {args.input}")

    style_map = load_style_map(args.input)
    device = resolve_device(args.device)
    print(f"Device: {device}")
    print(f"Mode: {args.mode} | Images: {len(images)}")
    print("Loading pretrained models; the first run downloads weights...")
    load_start = time.perf_counter()
    models = load_models(args.mode, device)
    print(f"Models ready in {time.perf_counter() - load_start:.1f}s")

    records = []
    for index, image_path in enumerate(images, start=1):
        print(f"[{index}/{len(images)}] {image_path.name}")
        try:
            record = process_image(
                image_path=image_path,
                output_dir=args.output,
                models=models,
                mode=args.mode,
                threshold=args.threshold,
                details=args.details,
                style=style_map.get(image_path.name, "未分类"),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  failed: {type(exc).__name__}: {exc}")
            continue
        records.append(record)
        summary = (
            f"  detections={record.detection_total}, persons={record.persons}, "
            f"deeplab={record.deeplab_person_ratio:.2f}"
        )
        if record.segformer_foreground_ratio is not None:
            summary += (
                f", segformer={record.segformer_foreground_ratio:.2f}, "
                f"iou={record.foreground_iou:.2f}"
            )
        print(summary)

    if records:
        for record in records:
            merge_summary(args.output, record)
    print(f"Done. Results: {args.output.resolve()}")
    print(f"Summary: {(args.output / 'summary.csv').resolve()}")


if __name__ == "__main__":
    main()
