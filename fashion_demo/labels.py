"""Label definitions and colour tables used by the fashion demo."""

from __future__ import annotations

# COCO category ids that are relevant to a fashion-demo image.
# The mapping follows torchvision's COCO_V1 category list.
FASHION_DETECTION_CLASSES: dict[int, str] = {
    1: "person",
    27: "backpack",
    28: "umbrella",
    31: "handbag",
    32: "tie",
    33: "suitcase",
}

# SegFormer ATR clothes-parsing labels, in model output order.
SEGFORMER_LABELS: list[str] = [
    "Background",
    "Hat",
    "Hair",
    "Sunglasses",
    "Upper-clothes",
    "Skirt",
    "Pants",
    "Dress",
    "Belt",
    "Left-shoe",
    "Right-shoe",
    "Face",
    "Left-leg",
    "Right-leg",
    "Left-arm",
    "Right-arm",
    "Bag",
    "Scarf",
]

# Classes that describe garments or accessories.  Skin/hair/body regions are
# excluded from the "clothing" overlay and statistics.
GARMENT_IDS: set[int] = {1, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17}
BODY_IDS: set[int] = {2, 11, 12, 13, 14, 15}

# Distinct colours for the 18 classes.  Body regions use mellow skin tones so
# that the garment colours remain dominant.
SEGFORMER_COLORS: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (196, 150, 87),
    2: (90, 77, 65),
    3: (32, 32, 36),
    4: (214, 72, 96),
    5: (232, 152, 66),
    6: (61, 107, 158),
    7: (172, 65, 141),
    8: (106, 83, 67),
    9: (56, 91, 70),
    10: (80, 118, 92),
    11: (232, 193, 165),
    12: (224, 184, 153),
    13: (211, 171, 142),
    14: (226, 187, 156),
    15: (214, 176, 148),
    16: (127, 105, 78),
    17: (192, 158, 98),
}

# In the upper-body-focused figures, left/right shoes can be shown as one
# logical "Shoes" group in legends while the underlying pixel labels remain.
DISPLAY_GROUPS: dict[str, set[int]] = {
    "Hat": {1},
    "Sunglasses": {3},
    "Upper-clothes": {4},
    "Skirt": {5},
    "Pants": {6},
    "Dress": {7},
    "Belt": {8},
    "Shoes": {9, 10},
    "Bag": {16},
    "Scarf": {17},
}

DETECTION_COLORS: dict[str, tuple[int, int, int]] = {
    "person": (255, 255, 255),
    "backpack": (212, 175, 55),
    "umbrella": (212, 175, 55),
    "handbag": (212, 175, 55),
    "tie": (212, 175, 55),
    "suitcase": (212, 175, 55),
}
