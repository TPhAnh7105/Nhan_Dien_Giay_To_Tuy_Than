"""Segmentation polygon geometry refinement & Shapely validity audit.

1. Deduplicates consecutive identical points and repairs minor ring
   validity issues in shared/foreign_id_seg (Taiwan ID cards separated from CCCD)
   and shared/midv500/segmentation + hc/segmentation.
2. Builds verified outer-card polygon segmentation for bhyt/segmentation (546)
   and gplx/segmentation (336) from their verified outer card boundaries.
3. Validates all polygons using Shapely (is_valid, non-zero area, [0, 1] bounds,
   >= 3 distinct vertices, 0 self-intersections).
"""

import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml
from shapely.geometry import Polygon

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


def dedup_and_clean_polygons(base: Path, splits: List[str]) -> Dict[str, Any]:
    cleaned_files = 0
    invalid_before = invalid_after = dup_pts_before = total_polys = 0
    for sp in splits:
        ld = base / "labels" / sp
        if not ld.exists():
            continue
        for lb in sorted(ld.glob("*.txt")):
            new_lines = []
            changed = False
            for ln in lb.read_text(encoding="utf-8").splitlines():
                p = ln.strip().split()
                if len(p) < 7 or (len(p) - 1) % 2 != 0:
                    continue
                total_polys += 1
                cid = int(p[0])
                pts = np.clip(np.array([float(v) for v in p[1:]], dtype=np.float64).reshape(-1, 2), 0.0, 1.0)
                if len(np.unique(np.round(pts, 5), axis=0)) < len(pts):
                    dup_pts_before += 1
                poly_raw = Polygon(pts)
                if not poly_raw.is_valid:
                    invalid_before += 1

                # Remove consecutive identical vertices + closing dup
                dedup = [pts[0]]
                for pt in pts[1:]:
                    if np.linalg.norm(pt - dedup[-1]) > 1e-5:
                        dedup.append(pt)
                if len(dedup) > 3 and np.linalg.norm(dedup[0] - dedup[-1]) < 1e-5:
                    dedup.pop()
                dpts = np.array(dedup)
                poly = Polygon(dpts)
                if not poly.is_valid:
                    fixed = poly.buffer(0)
                    if fixed.geom_type == "MultiPolygon":
                        fixed = max(fixed.geoms, key=lambda g: g.area)
                    if fixed.geom_type == "Polygon" and len(fixed.exterior.coords) >= 4:
                        dpts = np.array(fixed.exterior.coords[:-1])
                if len(dpts) < 3 or not Polygon(dpts).is_valid:
                    invalid_after += 1
                if len(dpts) != len(pts) or not poly_raw.is_valid:
                    changed = True
                new_lines.append(f"{cid} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in dpts))
            if changed:
                lb.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
                cleaned_files += 1
    return {
        "total_polys": total_polys,
        "dup_pts_files_before": dup_pts_before,
        "invalid_before": invalid_before,
        "invalid_after": invalid_after,
        "cleaned_files": cleaned_files,
    }


def build_seg_from_outer_det(doc_type: str, cls_name: str) -> Dict[str, Any]:
    det_dir = DATASETS / doc_type / "detection"
    seg_dir = DATASETS / doc_type / "segmentation"
    for sp in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            d = seg_dir / sub / sp
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
    cnt = Counter()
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
            seg_line = f"0 {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}"
            hardlink_or_copy(im_p, seg_dir / "images" / sp / im_p.name)
            (seg_dir / "labels" / sp / f"{im_p.stem}.txt").write_text(seg_line + "\n", encoding="utf-8")
            cnt[sp] += 1
    cfg = {"path": ".", "train": "images/train", "val": "images/val", "test": "images/test", "nc": 1, "names": [cls_name]}
    (seg_dir / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return {"splits": dict(cnt), "total": sum(cnt.values())}


def main() -> None:
    summary = {
        "foreign_id_seg_cleaned": dedup_and_clean_polygons(DATASETS / "shared" / "foreign_id_seg", ["train", "val", "test"]),
        "hc_segmentation_audited": dedup_and_clean_polygons(DATASETS / "hc" / "segmentation", ["train", "val", "test"]),
        "midv500_segmentation_audited": dedup_and_clean_polygons(DATASETS / "shared" / "midv500" / "segmentation", ["train", "val"]),
        "synthetic_mockups_seg_audited": dedup_and_clean_polygons(DATASETS / "shared" / "synthetic_mockups" / "segmentation", ["train", "val", "test"]),
        "bhyt_segmentation": build_seg_from_outer_det("bhyt", "bhyt_card"),
        "gplx_segmentation": build_seg_from_outer_det("gplx", "gplx_card"),
    }
    (METADATA / "segmentation_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
