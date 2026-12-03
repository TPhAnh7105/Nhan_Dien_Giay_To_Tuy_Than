"""Crop quadrilateral text regions from VinText into a Text Recognition dataset.

Features:
- Processes all readable text regions (skips '###' masked/unreadable tokens).
- Preserves original train/valid/test splits to prevent data leakage.
- Idempotent: skips existing valid non-empty crop images.
- Validates cropped images and gt.txt alignment, writing crop_stats.json.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
VINTEXT_DIR = ROOT / "New folder" / "vintext" / "vietnamese"
OUT_DIR = ROOT / "datasets" / "shared" / "vintext" / "recognition"

SPLITS = {
    "train": "train_images",
    "val": "test_image",
    "test": "unseen_test_images",
}


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def warp_quad(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = order_quad_points(pts)
    (tl, tr, br, bl) = rect
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 4 or height < 4:
        return np.empty((0, 0, 3), dtype=np.uint8)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    mat = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(img, mat, (width, height))


def is_valid_crop(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as im:
            w, h = im.size
        return w >= 4 and h >= 4
    except Exception:
        return False


def process_single_image(args: Tuple[Path, Path, Path]) -> Tuple[List[str], dict]:
    im_path, lbl_path, crop_dir = args
    stats = {"saved": 0, "reused": 0, "skipped_masked": 0, "skipped_empty": 0, "bad_line": 0, "corrupt_src": 0}
    lines_out: List[str] = []

    raw_lines = lbl_path.read_text(encoding="utf-8").splitlines()
    # Quick check if all valid crops already exist before decoding full source image
    parsed = []
    need_decode = False
    for idx, raw_line in enumerate(raw_lines):
        if not raw_line.strip():
            continue
        parts = raw_line.split(",", 8)
        if len(parts) < 9:
            stats["bad_line"] += 1
            continue
        text = parts[8].strip()
        if not text or text == "###":
            stats["skipped_masked"] += 1
            continue
        try:
            coords = np.array([float(v) for v in parts[:8]], dtype="float32").reshape(4, 2)
        except ValueError:
            stats["bad_line"] += 1
            continue
        out_name = f"{im_path.stem}_{idx:03d}.jpg"
        out_img_path = crop_dir / out_name
        parsed.append((idx, text, coords, out_name, out_img_path))
        if not (out_img_path.exists() and out_img_path.stat().st_size > 0):
            need_decode = True

    img = None
    if need_decode:
        img = cv2.imread(str(im_path))
        if img is None:
            stats["corrupt_src"] += 1
            return lines_out, stats

    for idx, text, coords, out_name, out_img_path in parsed:
        if out_img_path.exists() and out_img_path.stat().st_size > 0:
            stats["reused"] += 1
            lines_out.append(f"images/{out_name}\t{text}")
            continue
        crop = warp_quad(img, coords)
        if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
            stats["skipped_empty"] += 1
            continue
        ok = cv2.imwrite(str(out_img_path), crop)
        if not ok or not out_img_path.exists() or out_img_path.stat().st_size == 0:
            stats["skipped_empty"] += 1
            continue
        stats["saved"] += 1
        lines_out.append(f"images/{out_name}\t{text}")

    return lines_out, stats


def process_split(split_name: str, folder_name: str, max_images: int = 0, workers: int = 8) -> dict:
    img_dir = VINTEXT_DIR / folder_name
    lbl_dir = VINTEXT_DIR / "labels"
    out_split = OUT_DIR / split_name
    crop_dir = out_split / "images"
    crop_dir.mkdir(parents=True, exist_ok=True)
    gt_path = out_split / "gt.txt"

    images = sorted(img_dir.glob("*"))
    if max_images > 0:
        images = images[:max_images]

    tasks = []
    missing_label = 0
    for im_path in images:
        stem = im_path.stem[2:] if im_path.stem.startswith("im") else im_path.stem
        lbl_path = lbl_dir / f"gt_{int(stem)}.txt"
        if not lbl_path.exists():
            missing_label += 1
            continue
        tasks.append((im_path, lbl_path, crop_dir))

    agg = {
        "source_images": len(images),
        "missing_label": missing_label,
        "saved": 0,
        "reused": 0,
        "skipped_masked": 0,
        "skipped_empty": 0,
        "bad_line": 0,
        "corrupt_src": 0,
        "total_valid_crops": 0,
    }
    all_lines: List[str] = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for lines_out, st in ex.map(process_single_image, tasks):
            all_lines.extend(lines_out)
            for k in ["saved", "reused", "skipped_masked", "skipped_empty", "bad_line", "corrupt_src"]:
                agg[k] += st[k]

    agg["total_valid_crops"] = len(all_lines)
    gt_path.write_text("\n".join(all_lines) + ("\n" if all_lines else ""), encoding="utf-8")

    # Verify every gt.txt entry maps to an existing non-empty file
    missing_crop = sum(1 for ln in all_lines if not (out_split / ln.split("\t", 1)[0]).exists())
    agg["missing_crop_files"] = missing_crop
    return agg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images-per-split", type=int, default=0, help="Optional limit (0 = all images)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split_name, folder_name in SPLITS.items():
        res = process_split(split_name, folder_name, args.max_images_per_split, args.workers)
        summary[split_name] = res
        print(f"VinText crop [{split_name}]: {res}", flush=True)

    (OUT_DIR / "crop_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
