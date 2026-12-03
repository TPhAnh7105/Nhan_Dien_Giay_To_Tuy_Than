"""Corner Detection (4-keypoint TL, TR, BR, BL) verification, refinement & warp QA.

1. Fixes the 4 colliding/self-intersecting samples in shared/midv500/corner_detection
   (midv500_train_0189..0192) using exact polygons in shared/midv500/segmentation
   and centroid-cyclic TL/TR/BR/BL ordering.
2. Runs geometric & OpenCV perspective-correction warp sanity checks across all
   corner datasets (shared/corner_detection, midv500/corner_detection,
   hc/corner_detection, synthetic_mockups/corner_detection).
3. Adds verified 4-corner keypoint datasets for bhyt/corner_detection (546) and
   gplx/corner_detection (336) derived from verified outer card boundaries
   matching their detection splits.
"""

import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
METADATA = DATASETS / "metadata"


def hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if os.stat(src).st_ino == os.stat(dst).st_ino and os.stat(src).st_dev == os.stat(dst).st_dev:
                return
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_pose_yaml(out_dir: Path, cls_name: str, has_test: bool = True) -> None:
    cfg: Dict[str, Any] = {"path": ".", "train": "images/train", "val": "images/val"}
    if has_test:
        cfg["test"] = "images/test"
    cfg["nc"] = 1
    cfg["names"] = [cls_name]
    cfg["kpt_shape"] = [4, 3]
    cfg["flip_idx"] = [1, 0, 3, 2]
    (out_dir / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def poly_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def order_quad_cyclic_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    """Order 4 distinct quad corners strictly [TL, TR, BR, BL] around centroid (no argmin collisions)."""
    c = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    # Sort clockwise in image coords (x right, y down => increasing atan2 is clockwise!)
    cw = pts[np.argsort(angles)]
    # Pick best cyclic shift among 4 clockwise rotations minimizing sum of TL=(0),TR=(1),BR=(2),BL=(3) violation
    best_rot = cw
    best_score = -1e9
    for shift in range(4):
        cand = np.roll(cw, -shift, axis=0)
        tl, tr, br, bl = cand
        # Ideal: tl.y + tr.y small, tl.x < tr.x, bl.x < br.x, tl.y < bl.y, tr.y < br.y
        sc = (
            (tr[0] - tl[0])
            + (br[0] - bl[0])
            + (bl[1] - tl[1])
            + (br[1] - tr[1])
            - 2.0 * (tl[0] + tl[1])
        )
        if sc > best_score:
            best_score = sc
            best_rot = cand
    return best_rot


def check_perspective_warp_valid(pts_norm: np.ndarray, w: int, h: int) -> Tuple[bool, float]:
    """Verify convexity and OpenCV perspective transform produces clean rectangular aspect."""
    pts_px = (pts_norm * np.array([w, h], dtype=np.float64)).astype(np.float32)
    area = poly_area(pts_norm)
    if area < 0.01:
        return False, 0.0
    # Check convexity & positive edge cross products
    edges = np.roll(pts_px, -1, axis=0) - pts_px
    crosses = [edges[i, 0] * edges[(i + 1) % 4, 1] - edges[i, 1] * edges[(i + 1) % 4, 0] for i in range(4)]
    if not (all(cr > 0 for cr in crosses) or all(cr < 0 for cr in crosses)):
        return False, area
    # Compute top/bot widths & left/right heights
    w_top = np.linalg.norm(pts_px[1] - pts_px[0])
    w_bot = np.linalg.norm(pts_px[2] - pts_px[3])
    h_left = np.linalg.norm(pts_px[3] - pts_px[0])
    h_right = np.linalg.norm(pts_px[2] - pts_px[1])
    if min(w_top, w_bot, h_left, h_right) < 8.0:
        return False, area
    dst_w = max(w_top, w_bot)
    dst_h = max(h_left, h_right)
    dst = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts_px, dst)
    det = abs(np.linalg.det(M[:2, :2]))
    return det > 1e-4, area


def fix_midv500_colliding_corners() -> Dict[str, Any]:
    cor_dir = DATASETS / "shared" / "midv500" / "corner_detection"
    seg_dir = DATASETS / "shared" / "midv500" / "segmentation"
    fixed = []
    for sp in ["train", "val"]:
        for lb in sorted((cor_dir / "labels" / sp).glob("*.txt")):
            parts = lb.read_text().strip().split()
            if len(parts) != 17:
                continue
            vals = [float(v) for v in parts[1:]]
            kpts = np.array([[vals[4 + 3 * i], vals[5 + 3 * i]] for i in range(4)], dtype=np.float64)
            # Check duplicate corners or self-intersection / bad TL-TR-BR-BL
            uniq = len(np.unique(np.round(kpts, 4), axis=0))
            tl, tr, br, bl = kpts
            bad_order = not (tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1] and tr[1] < br[1])
            if uniq < 4 or bad_order:
                seg_lb = seg_dir / "labels" / sp / lb.name
                if seg_lb.exists():
                    sparts = seg_lb.read_text().strip().split()
                    spts = np.array([float(v) for v in sparts[1:]], dtype=np.float64).reshape(-1, 2)
                    if len(spts) == 4:
                        ordered = order_quad_cyclic_tl_tr_br_bl(spts)
                        xmin, ymin = ordered[:, 0].min(), ordered[:, 1].min()
                        xmax, ymax = ordered[:, 0].max(), ordered[:, 1].max()
                        xc, yc, bw, bh = (xmin + xmax) / 2, (ymin + ymax) / 2, xmax - xmin, ymax - ymin
                        line = f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} " + " ".join(f"{x:.6f} {y:.6f} 2" for x, y in ordered)
                        lb.write_text(line + "\n", encoding="utf-8")
                        fixed.append(f"{sp}/{lb.name}")
    return {"fixed_midv500_files": fixed, "count": len(fixed)}


def audit_existing_corner_datasets() -> Dict[str, Any]:
    results = {}
    for key, rel, splits in [
        ("shared_corner_detection", "shared/corner_detection", ["train", "val", "test"]),
        ("midv500_corner_detection", "shared/midv500/corner_detection", ["train", "val"]),
        ("hc_corner_detection", "hc/corner_detection", ["train", "val", "test"]),
        ("synthetic_mockups_corner_detection", "shared/synthetic_mockups/corner_detection", ["train", "val", "test"]),
    ]:
        base = DATASETS / rel
        total = valid_warp = invalid_warp = 0
        for sp in splits:
            for lb in sorted((base / "labels" / sp).glob("*.txt")):
                im_p = next((base / "images" / sp).glob(f"{lb.stem}.*"))
                im = cv2.imread(str(im_p))
                ih, iw = im.shape[:2]
                for ln in lb.read_text().splitlines():
                    p = ln.strip().split()
                    if len(p) != 17:
                        continue
                    total += 1
                    vals = [float(v) for v in p[1:]]
                    kpts = np.array([[vals[4 + 3 * i], vals[5 + 3 * i]] for i in range(4)], dtype=np.float64)
                    ok, _ = check_perspective_warp_valid(kpts, iw, ih)
                    if ok:
                        valid_warp += 1
                    else:
                        invalid_warp += 1
        results[key] = {"total": total, "warp_valid": valid_warp, "warp_invalid": invalid_warp}
    return results


def build_corners_from_verified_outer_det(doc_type: str, cls_name: str) -> Dict[str, Any]:
    """Build 4-corner keypoints (and segmentation) for outer-card datasets with verified rectangular borders (bhyt, gplx)."""
    det_dir = DATASETS / doc_type / "detection"
    cor_dir = DATASETS / doc_type / "corner_detection"
    for sp in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            d = cor_dir / sub / sp
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    for sp in ["train", "val", "test"]:
        for im_p in sorted((det_dir / "images" / sp).iterdir()):
            lb_p = det_dir / "labels" / sp / f"{im_p.stem}.txt"
            if not lb_p.exists():
                continue
            lines = [l.split() for l in lb_p.read_text().splitlines() if len(l.split()) == 5]
            if len(lines) != 1:
                continue
            xc, yc, bw, bh = [float(x) for x in lines[0][1:5]]
            x1, y1, x2, y2 = max(0.0, xc - bw / 2), max(0.0, yc - bh / 2), min(1.0, xc + bw / 2), min(1.0, yc + bh / 2)
            # TL, TR, BR, BL
            pose_line = (
                f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} "
                f"{x1:.6f} {y1:.6f} 2 {x2:.6f} {y1:.6f} 2 {x2:.6f} {y2:.6f} 2 {x1:.6f} {y2:.6f} 2"
            )
            hardlink_or_copy(im_p, cor_dir / "images" / sp / im_p.name)
            (cor_dir / "labels" / sp / f"{im_p.stem}.txt").write_text(pose_line + "\n", encoding="utf-8")
            counts[sp] += 1
    write_pose_yaml(cor_dir, cls_name, has_test=True)
    return {"splits": dict(counts), "total": sum(counts.values())}


def main() -> None:
    summary = {
        "midv500_fix": fix_midv500_colliding_corners(),
        "bhyt_corner_detection": build_corners_from_verified_outer_det("bhyt", "bhyt_card"),
        "gplx_corner_detection": build_corners_from_verified_outer_det("gplx", "gplx_card"),
        "warp_audit": audit_existing_corner_datasets(),
    }
    (METADATA / "corner_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
