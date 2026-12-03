"""Merge multiple YOLOv8 detection datasets into a unified dataset.

Preserves original annotations, converts polygon annotations to axis-aligned YOLO bboxes,
and deduplicates exact SHA-256 image matches across splits to avoid leakage.
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def line_to_bbox(parts: List[str], nc: int) -> Optional[Tuple[int, float, float, float, float]]:
    if len(parts) < 5:
        return None
    try:
        cid = int(parts[0])
        vals = [float(v) for v in parts[1:]]
    except ValueError:
        return None
    if cid < 0 or cid >= nc:
        return None
    if len(vals) == 4:
        xc, yc, bw, bh = vals
        xmin = max(0.0, min(1.0, xc - bw / 2.0))
        xmax = max(0.0, min(1.0, xc + bw / 2.0))
        ymin = max(0.0, min(1.0, yc - bh / 2.0))
        ymax = max(0.0, min(1.0, yc + bh / 2.0))
    elif len(vals) >= 6 and len(vals) % 2 == 0:
        xs = [max(0.0, min(1.0, v)) for v in vals[0::2]]
        ys = [max(0.0, min(1.0, v)) for v in vals[1::2]]
        xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    else:
        return None
    bw, bh = xmax - xmin, ymax - ymin
    if bw <= 1e-5 or bh <= 1e-5:
        return None
    return cid, (xmin + xmax) / 2.0, (ymin + ymax) / 2.0, bw, bh


def merge_datasets(source_dirs: List[Path], out_dir: Path, deduplicate: bool = True) -> dict:
    unified_names: List[str] = []
    for src in source_dirs:
        if not (src / "data.yaml").exists():
            continue
        cfg = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
        for n in cfg.get("names", []):
            if n not in unified_names:
                unified_names.append(n)
    name_to_id = {n: i for i, n in enumerate(unified_names)}

    seen_hashes: Dict[str, str] = {}
    stats = {"train": 0, "val": 0, "test": 0, "skipped_duplicates": 0}

    for sp in ["train", "val", "test"]:
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    for src in source_dirs:
        if not (src / "data.yaml").exists():
            continue
        cfg = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
        src_names = cfg["names"]

        for sp in ["train", "val", "test"]:
            img_dir = src / "images" / sp
            if not img_dir.exists():
                continue
            for im in sorted(img_dir.iterdir()):
                if not im.is_file():
                    continue
                if deduplicate:
                    h = sha256_file(im)
                    if h in seen_hashes:
                        stats["skipped_duplicates"] += 1
                        continue
                    seen_hashes[h] = f"{sp}/{im.name}"
                lbl = src / "labels" / sp / f"{im.stem}.txt"
                remapped = []
                if lbl.exists():
                    for ln in lbl.read_text(encoding="utf-8").splitlines():
                        parts = ln.strip().split()
                        parsed = line_to_bbox(parts, len(src_names))
                        if parsed is None:
                            continue
                        orig_id, xc, yc, bw, bh = parsed
                        orig_name = src_names[orig_id]
                        if orig_name not in name_to_id:
                            continue
                        remapped.append(f"{name_to_id[orig_name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                out_im = out_dir / "images" / sp / f"{src.name}_{im.name}"
                out_lb = out_dir / "labels" / sp / f"{src.name}_{im.stem}.txt"
                if not out_im.exists():
                    try:
                        os.link(im, out_im)
                    except OSError:
                        shutil.copy2(im, out_im)
                out_lb.write_text("\n".join(remapped) + ("\n" if remapped else ""), encoding="utf-8")
                stats[sp] += 1

    (out_dir / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": len(unified_names),
                "names": unified_names,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sources",
        nargs="+",
        default=[
            str(ROOT / "datasets" / "cccd" / "detection"),
            str(ROOT / "datasets" / "hc" / "detection"),
        ],
    )
    parser.add_argument("--out", default=str(ROOT / "datasets" / "shared" / "merged_detection"))
    parser.add_argument("--no-dedup", action="store_true")
    args = parser.parse_args()
    res = merge_datasets([Path(s) for s in args.sources], Path(args.out), deduplicate=not args.no_dedup)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
