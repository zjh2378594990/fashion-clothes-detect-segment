"""Visualisation helpers for detection boxes and parsing masks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .labels import (
    BODY_IDS,
    DETECTION_COLORS,
    DISPLAY_GROUPS,
    GARMENT_IDS,
    SEGFORMER_COLORS,
    SEGFORMER_LABELS,
)

CREAM = (247, 244, 238)
INK = (31, 35, 40)
BURGUNDY = (122, 38, 58)
GOLD = (176, 138, 90)
TEAL = (45, 140, 160)


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = ["arialbd.ttf", "arial.ttf"] if bold else ["arial.ttf"]
    names += ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"] if bold else ["DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _box_color(label: str) -> tuple[int, int, int]:
    return DETECTION_COLORS.get(label, GOLD)


def draw_detection_boxes(
    image: Image.Image,
    detections: list[object],
    font_size: int | None = None,
) -> Image.Image:
    """Draw Faster R-CNN boxes and labels without modifying the input."""
    result = image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    size = font_size or max(14, int(result.width * 0.016))
    font = _font(size, bold=True)
    for detection in detections:
        box = [int(round(v)) for v in detection.box]
        color = _box_color(detection.label)
        # A dark under-stroke keeps white boxes visible on bright clothing.
        draw.rectangle(box, outline=(0, 0, 0), width=5)
        draw.rectangle(box, outline=color, width=3)
        text = f"{detection.label} {detection.score:.2f}"
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x0 = max(3, min(box[0], result.width - text_w - 12))
        y0 = box[1] - text_h - 12
        if y0 < 2:
            y0 = min(result.height - text_h - 12, box[1] + 4)
        draw.rounded_rectangle(
            (x0, y0, x0 + text_w + 12, y0 + text_h + 10),
            radius=5,
            fill=color,
        )
        draw.text((x0 + 6, y0 + 3), text, fill=(15, 15, 15), font=font)
    return result


def overlay_parsing(
    image: Image.Image,
    mask: np.ndarray,
    include_body: bool = False,
    alpha: float = 0.55,
) -> Image.Image:
    """Blend a class-index mask over the image and draw fine outlines."""
    base = image.convert("RGB")
    mask = np.asarray(mask)
    allowed = GARMENT_IDS | (BODY_IDS if include_body else set())
    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    for class_id, color in SEGFORMER_COLORS.items():
        if class_id == 0 or class_id not in allowed:
            continue
        region = mask == class_id
        if not region.any():
            continue
        rgba[region, 0] = color[0]
        rgba[region, 1] = color[1]
        rgba[region, 2] = color[2]
        rgba[region, 3] = int(255 * alpha)
    overlay = Image.fromarray(rgba, mode="RGBA")
    result = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")

    # Thin white class outlines make neighbouring garments easier to separate.
    visible = np.isin(mask, list(allowed))
    edge = np.zeros(mask.shape, dtype=bool)
    edge[:-1, :] |= (mask[:-1, :] != mask[1:, :]) & visible[:-1, :] & visible[1:, :]
    edge[:, :-1] |= (mask[:, :-1] != mask[:, 1:]) & visible[:, :-1] & visible[:, 1:]
    edge &= mask != 0
    if edge.any():
        arr = np.asarray(result).copy()
        arr[edge] = (255, 255, 255)
        result = Image.fromarray(arr)
    return result


def overlay_person(image: Image.Image, person_mask: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a single binary person mask (the DeepLabV3 baseline)."""
    base = image.convert("RGB")
    person = np.asarray(person_mask).astype(bool)
    rgba = np.zeros((person.shape[0], person.shape[1], 4), dtype=np.uint8)
    rgba[person] = (*TEAL, int(255 * alpha))
    overlay = Image.fromarray(rgba, mode="RGBA")
    result = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    edge = np.zeros(person.shape, dtype=bool)
    edge[:-1, :] |= person[:-1, :] != person[1:, :]
    edge[:, :-1] |= person[:, :-1] != person[:, 1:]
    if edge.any():
        arr = np.asarray(result).copy()
        arr[edge] = (255, 255, 255)
        result = Image.fromarray(arr)
    return result


def _segments_for_detections(detections: list[object]) -> list[str]:
    if not detections:
        return ["none above threshold"]
    return [f"{d.label} {d.score:.2f}" for d in detections[:7]]


def _class_segments(
    mask: np.ndarray,
    include_body: bool,
    limit: int = 7,
) -> list[tuple[tuple[int, int, int], str]]:
    counts = np.bincount(np.asarray(mask).ravel(), minlength=len(SEGFORMER_LABELS))
    items: list[tuple[int, tuple[int, int, int], str]] = []
    for name, ids in DISPLAY_GROUPS.items():
        count = int(sum(counts[i] for i in ids))
        if count == 0:
            continue
        representative = min(ids)
        items.append((count, SEGFORMER_COLORS[representative], name))
    if include_body:
        # Body classes are visible in the image but not repeated in the footer.
        pass
    items.sort(key=lambda item: item[0], reverse=True)
    return [(color, name) for _, color, name in items[:limit]]


def add_footer(
    image: Image.Image,
    rows: list[tuple[str, list[str] | list[tuple[tuple[int, int, int], str]]]],
    font_size: int = 18,
) -> Image.Image:
    """Append a cream legend band with wrapping text and colour swatches."""
    if not rows:
        return image
    pad = 18
    line_h = font_size + 14
    font = _font(font_size)
    bold = _font(font_size, bold=True)
    width = image.width
    max_width = width - 2 * pad
    # Start with a generous band; crop to the actually used height.
    canvas = Image.new("RGB", (width, image.height + 240), CREAM)
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line((0, image.height, width, image.height), fill=GOLD, width=2)
    y = image.height + pad
    for prefix, items in rows:
        x = pad
        prefix_font = bold
        draw.text((x, y), prefix, fill=BURGUNDY, font=prefix_font)
        x += draw.textlength(prefix + "  ", font=prefix_font)
        for item in items:
            if isinstance(item, tuple):
                color, text = item
                swatch = 16
                if x + swatch + 8 + draw.textlength(text, font=font) > max_width:
                    x = pad
                    y += line_h
                draw.rectangle((x, y + 4, x + swatch, y + 4 + swatch), fill=color)
                x += swatch + 8
                draw.text((x, y), text, fill=INK, font=font)
                x += draw.textlength(text, font=font) + 22
            else:
                if x + draw.textlength(item, font=font) > max_width:
                    x = pad
                    y += line_h
                draw.text((x, y), item, fill=INK, font=font)
                x += draw.textlength(item, font=font) + 22
        y += line_h
    used_height = min(canvas.height, y + pad - 4)
    return canvas.crop((0, 0, width, used_height))


def make_combined(
    image: Image.Image,
    mask: np.ndarray,
    detections: list[object],
) -> Image.Image:
    parsed = overlay_parsing(image, mask, include_body=False, alpha=0.55)
    boxed = draw_detection_boxes(parsed, detections)
    rows = [
        ("DETECTION", _segments_for_detections(detections)),
        ("PARSING", _class_segments(mask, include_body=False)),
    ]
    return add_footer(boxed, rows)


def make_baseline(
    image: Image.Image,
    person_mask: np.ndarray,
    detections: list[object],
    person_ratio: float,
) -> Image.Image:
    masked = overlay_person(image, person_mask, alpha=0.42)
    boxed = draw_detection_boxes(masked, detections)
    rows = [
        ("DETECTION", _segments_for_detections(detections)),
        ("DEEPLABV3", [((TEAL), f"person mask ({person_ratio * 100:.1f}% of pixels)")]),
    ]
    return add_footer(boxed, rows)


def make_detection_detail(image: Image.Image, detections: list[object]) -> Image.Image:
    boxed = draw_detection_boxes(image, detections)
    return add_footer(boxed, [("FASTER R-CNN", _segments_for_detections(detections))])


def make_parsing_detail(
    image: Image.Image,
    mask: np.ndarray,
    include_body: bool = True,
) -> Image.Image:
    parsed = overlay_parsing(image, mask, include_body=include_body, alpha=0.55)
    return add_footer(parsed, [("SEGFORMER", _class_segments(mask, include_body=include_body))])


def _tile(image: Image.Image, title: str, size: int = 1000) -> Image.Image:
    padded = ImageOps.pad(
        image.convert("RGB"),
        (size, size),
        color=CREAM,
        method=Image.Resampling.LANCZOS,
    )
    header = 64
    canvas = Image.new("RGB", (size, size + header), CREAM)
    canvas.paste(padded, (0, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((22, 16), title, fill=INK, font=_font(28, bold=True))
    draw.line((0, header - 1, size, header - 1), fill=GOLD, width=2)
    return canvas


def make_panel(
    original: Image.Image,
    detection: Image.Image,
    baseline: Image.Image,
    combined: Image.Image,
    out_path: Path,
    size: int = 1000,
) -> None:
    """Save a 2x2 original / detection / baseline / combined panel."""
    tiles = [
        _tile(original, "Original", size),
        _tile(detection, "Faster R-CNN detection", size),
        _tile(baseline, "DeepLabV3 baseline", size),
        _tile(combined, "Faster R-CNN + SegFormer", size),
    ]
    gap = 22
    panel = Image.new(
        "RGB",
        (2 * size + 3 * gap, 2 * (size + 64) + 3 * gap),
        CREAM,
    )
    for i, tile in enumerate(tiles):
        x = gap + (i % 2) * (size + gap)
        y = gap + (i // 2) * (size + 64 + gap)
        panel.paste(tile, (x, y))
    panel.save(out_path, quality=93)


def make_scaled_copy(image: Image.Image, max_side: int = 1600) -> Image.Image:
    if max(image.size) <= max_side:
        return image
    scale = max_side / max(image.size)
    return image.resize(
        (round(image.width * scale), round(image.height * scale)),
        Image.Resampling.LANCZOS,
    )


def save_jpeg(image: Image.Image, path: Path, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="JPEG", quality=quality, optimize=True)
