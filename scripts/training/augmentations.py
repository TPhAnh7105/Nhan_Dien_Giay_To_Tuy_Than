"""Task-specific augmentation policies and OpenCV/Torchvision transforms (Phase 4).

Strictly enforced guarantees:
- Augmentation is ONLY ever applied to the `train` split. `val`, `test`, and
  `evaluation/end_to_end` remain completely deterministic and unaugmented.
- OCR / Field Detection / Document Detection NEVER apply horizontal or vertical
  flips (`fliplr=0.0`, `flipud=0.0`) so Vietnamese text chirality is preserved.
- Corner Detection disables Mosaic (`mosaic=0.0`) and flips (`fliplr=0.0`) so
  [TL, TR, BR, BL] keypoint topology is never corrupted.
- Orientation Classification strictly disables ALL rotation and flip ops
  (`degrees=0.0`, `fliplr=0.0`, `flipud=0.0`) so 0/90/180/270 labels stay exact.
"""

from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image


TASK_AUG_POLICIES: Dict[str, Dict[str, Any]] = {
    "document_detection": {
        "fliplr": 0.0,
        "flipud": 0.0,
        "degrees": 15.0,
        "translate": 0.10,
        "scale": 0.30,
        "shear": 3.0,
        "perspective": 0.0005,
        "mosaic": 0.50,
        "mixup": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.40,
        "hsv_v": 0.35,
        "rationale": "Preserve upright card text chirality (no flips); allow mild tilt, scale, perspective, and lighting jitter.",
    },
    "corner_detection": {
        "fliplr": 0.0,
        "flipud": 0.0,
        "degrees": 25.0,
        "translate": 0.10,
        "scale": 0.30,
        "shear": 5.0,
        "perspective": 0.0008,
        "mosaic": 0.0,
        "mixup": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.40,
        "hsv_v": 0.35,
        "rationale": "Disable Mosaic & flips so 4-corner [TL,TR,BR,BL] quads remain intact and never split across tiles.",
    },
    "orientation": {
        "fliplr": 0.0,
        "flipud": 0.0,
        "degrees": 0.0,
        "translate": 0.05,
        "scale": 0.10,
        "shear": 0.0,
        "perspective": 0.0,
        "mosaic": 0.0,
        "mixup": 0.0,
        "erasing": 0.10,
        "hsv_h": 0.015,
        "hsv_s": 0.40,
        "hsv_v": 0.35,
        "rationale": "Strictly forbid rotation and flips because orientation classes {0,90,180,270} depend on exact angle.",
    },
    "field_detection": {
        "fliplr": 0.0,
        "flipud": 0.0,
        "degrees": 8.0,
        "translate": 0.08,
        "scale": 0.25,
        "shear": 2.0,
        "perspective": 0.0003,
        "mosaic": 0.30,
        "mixup": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.35,
        "hsv_v": 0.35,
        "rationale": "Disable flips to preserve Vietnamese text reading order; keep rotation tight around field boxes.",
    },
    "text_recognition": {
        "fliplr": 0.0,
        "flipud": 0.0,
        "max_rotation_deg": 3.0,
        "brightness_delta": 0.20,
        "contrast_range": [0.80, 1.25],
        "gaussian_blur_p": 0.15,
        "jpeg_quality_range": [55, 95],
        "rationale": "Preserve tiny Vietnamese diacritics & character order; mild brightness/contrast/blur/JPEG compression only.",
    },
    "kie": {
        "token_dropout_p": 0.03,
        "ocr_noise_char_p": 0.0,
        "rationale": "Conservative token dropout only during optional training; keep BIO tags untouched.",
    },
}


class OcrTrainAugmenter:
    """Deterministic-seed safe photometric + micro-tilt augmenter for VietOCR train crops only."""

    def __init__(self, seed: int = 42, enabled: bool = True) -> None:
        self.rng = np.random.default_rng(seed)
        self.enabled = enabled

    def __call__(self, img: Image.Image) -> Image.Image:
        if not self.enabled:
            return img
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        h, w = arr.shape[:2]

        # 1. Tiny rotation [-2.5, +2.5] deg with border replicate (never flips!)
        if self.rng.random() < 0.35 and min(h, w) >= 12:
            angle = float(self.rng.uniform(-2.5, 2.5))
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            arr = cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # 2. Brightness & contrast jitter
        if self.rng.random() < 0.50:
            alpha = float(self.rng.uniform(0.85, 1.20))
            beta = float(self.rng.uniform(-18.0, 18.0))
            arr = np.clip(arr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # 3. Mild blur simulating camera defocus
        if self.rng.random() < 0.15:
            arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=float(self.rng.uniform(0.3, 0.8)))

        return Image.fromarray(arr)
