"""Idempotent dataset reorganization, deduplication, normalization, and leak-free splitting.

Target layout:
datasets/
├── cccd/ (detection, field_detection, recognition, kie)
├── gplx/ (detection, field_detection, recognition, kie)
├── bhyt/ (detection, field_detection, recognition, kie)
├── hc/   (detection, field_detection, recognition, kie, segmentation, corner_detection)
├── shared/
│   ├── vintext/ (detection, recognition)
│   ├── midv500/ (segmentation, corner_detection)
│   └── synthetic_mockups/ (detection, classification, segmentation, corner_detection, kie)
├── evaluation/end_to_end/
└── metadata/
"""

import hashlib
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
NEW_FOLDER = ROOT / "New folder"
METADATA = DATASETS / "metadata"

SEED = 42


def hardlink_or_copy(src: Path, dst: Path) -> None:
    """Create a hard link if possible (saving disk space), else copy."""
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash256(pil_gray: Image.Image) -> bytes:
    g = pil_gray.resize((17, 16), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = (arr[:, 1:] > arr[:, :-1]).flatten()
    return np.packbits(diff).tobytes()


def compute_dihedral_dhash256(pil_gray: Image.Image) -> List[bytes]:
    hashes = []
    cur = pil_gray
    for _ in range(4):
        hashes.append(compute_dhash256(cur))
        hashes.append(compute_dhash256(cur.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
        cur = cur.rotate(90)
    return hashes


def hamming_bytes(a: bytes, b: bytes) -> int:
    return sum((x ^ y).bit_count() for x, y in zip(a, b))


def parse_yolo_line_to_bbox(parts: List[str], nc: int) -> Optional[Tuple[int, float, float, float, float]]:
    """Convert either 5-token YOLO bbox or polygon annotation to clipped (cls, xc, yc, w, h)."""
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
        if bw <= 0 or bh <= 0:
            return None
        xmin = max(0.0, min(1.0, xc - bw / 2.0))
        xmax = max(0.0, min(1.0, xc + bw / 2.0))
        ymin = max(0.0, min(1.0, yc - bh / 2.0))
        ymax = max(0.0, min(1.0, yc + bh / 2.0))
    elif len(vals) >= 6 and len(vals) % 2 == 0:
        xs = [max(0.0, min(1.0, v)) for v in vals[0::2]]
        ys = [max(0.0, min(1.0, v)) for v in vals[1::2]]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
    else:
        return None

    bw = xmax - xmin
    bh = ymax - ymin
    if bw <= 1e-5 or bh <= 1e-5:
        return None
    xc = (xmin + xmax) / 2.0
    yc = (ymin + ymax) / 2.0
    return cid, xc, yc, bw, bh


def prepare_empty_structure() -> None:
    for doc_type in ["cccd", "gplx", "bhyt", "hc"]:
        for sub in ["detection", "field_detection", "recognition", "kie"]:
            (DATASETS / doc_type / sub).mkdir(parents=True, exist_ok=True)
    (DATASETS / "shared" / "vintext").mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)


def write_yolo_yaml(out_dir: Path, names: List[str], extra: Optional[Dict[str, Any]] = None, has_test: bool = True) -> None:
    cfg: Dict[str, Any] = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
    }
    if has_test:
        cfg["test"] = "images/test"
    cfg["nc"] = len(names)
    cfg["names"] = names
    if extra:
        cfg.update(extra)
    (out_dir / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def reset_split_dirs(base: Path, splits: List[str]) -> None:
    for kind in ["images", "labels"]:
        for sp in splits:
            d = base / kind / sp
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)


def process_cccd() -> Dict[str, Any]:
    """Deduplicate, normalize polygons->bboxes, separate doc/field labels, and split CCCD without leakage.

    Combines New folder/cccd (14 classes) with CCCD subset of datasets/raw/vietnamese_card_roboflow (if present).
    """
    src_nf = NEW_FOLDER / "cccd"
    src_vc = DATASETS / "raw" / "vietnamese_card_roboflow"
    det_dir = DATASETS / "cccd" / "detection"
    fld_dir = DATASETS / "cccd" / "field_detection"

    if not src_nf.exists() and not src_vc.exists():
        if (det_dir / "data.yaml").exists() and (fld_dir / "data.yaml").exists():
            return {"status": "ALREADY_ORGANIZED"}
        return {"status": "MISSING_SOURCE"}

    target_field_names = [
        "current_place1",
        "current_place2",
        "dob",
        "expire_date",
        "gender",
        "id",
        "id_",
        "issue_date",
        "name",
        "nationality",
        "origin_place1",
        "origin_place2",
        "personal_identifi",
    ]
    fld_name_to_id = {n: i for i, n in enumerate(target_field_names)}

    items: List[Tuple[str, Path, List[str], str]] = []
    if src_nf.exists():
        cfg_nf = yaml.safe_load((src_nf / "data.yaml").read_text(encoding="utf-8"))
        nf_names: List[str] = cfg_nf["names"]
        for sp in ["train", "valid", "test"]:
            im_dir = src_nf / sp / "images"
            if im_dir.exists():
                for im in sorted(im_dir.iterdir()):
                    if im.is_file():
                        items.append((sp, im, nf_names, "nf_cccd"))

    if src_vc.exists():
        cfg_vc = yaml.safe_load((src_vc / "data.yaml").read_text(encoding="utf-8"))
        vc_names: List[str] = cfg_vc["names"]
        for sp in ["train", "valid", "test"]:
            im_dir = src_vc / sp / "images"
            lb_dir = src_vc / sp / "labels"
            if not im_dir.exists():
                continue
            for im in sorted(im_dir.iterdir()):
                if not im.is_file():
                    continue
                lb = lb_dir / f"{im.stem}.txt"
                if not lb.exists():
                    continue
                cnames = {
                    vc_names[int(ln.split()[0])]
                    for ln in lb.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                }
                # Exclude GPLX and BHYT cards; keep CCCD front and CCCD back (issue_date-only)
                if "gplx" in cnames or "bhyt" in cnames:
                    continue
                if "cccd" in cnames or cnames == {"issue_date"}:
                    items.append((sp, im, vc_names, "vc_cccd"))

    def inspect_one(arg: Tuple[str, Path, List[str], str]) -> Dict[str, Any]:
        sp, im, src_names, origin = arg
        nc = len(src_names)
        sha = sha256_file(im)
        try:
            with Image.open(im) as pil:
                pil.load()
                w, h = pil.size
                gray = pil.convert("L")
                d0 = compute_dhash256(gray)
                dihedral = compute_dihedral_dhash256(gray)
                arr_g = np.asarray(gray, dtype=np.uint8)
                sharp = float(cv2.Laplacian(arr_g, cv2.CV_64F).var())
        except Exception:
            return {"ok": False, "sp": sp, "path": im, "sha": sha, "origin": origin}

        lb = im.parent.parent / "labels" / f"{im.stem}.txt"
        doc_boxes: List[Tuple[int, float, float, float, float]] = []
        fld_boxes: List[Tuple[int, float, float, float, float]] = []
        invalid_lines = 0
        if lb.exists():
            for raw in lb.read_text(encoding="utf-8").splitlines():
                parts = raw.strip().split()
                if not parts:
                    continue
                parsed = parse_yolo_line_to_bbox(parts, nc)
                if parsed is None:
                    invalid_lines += 1
                    continue
                cid, xc, yc, bw, bh = parsed
                cname = src_names[cid]
                if cname == "cccd":
                    doc_boxes.append((0, xc, yc, bw, bh))
                elif cname in fld_name_to_id:
                    fld_boxes.append((fld_name_to_id[cname], xc, yc, bw, bh))

        return {
            "ok": True,
            "sp": sp,
            "origin": origin,
            "path": im,
            "name": im.name,
            "stem": im.stem,
            "base": im.name.split(".rf.")[0],
            "sha": sha,
            "d0": d0,
            "dihedral": dihedral,
            "sharp": sharp,
            "w": w,
            "h": h,
            "doc_boxes": doc_boxes,
            "fld_boxes": fld_boxes,
            "has_card": len(doc_boxes) > 0,
            "total_boxes": len(doc_boxes) + len(fld_boxes),
            "invalid_lines": invalid_lines,
        }

    with ThreadPoolExecutor(max_workers=16) as ex:
        inspected = list(ex.map(inspect_one, items))

    corrupt_removed = sum(1 for r in inspected if not r["ok"])
    empty_removed = sum(1 for r in inspected if r["ok"] and r["total_boxes"] == 0)
    valid_rows = [r for r in inspected if r["ok"] and r["total_boxes"] > 0]

    # 1. Exact SHA-256 deduplication (keep richest/sharpest annotation)
    sha_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in valid_rows:
        sha_groups[r["sha"]].append(r)

    split_prio = {"test": 0, "valid": 1, "train": 2}
    uniq_sha: List[Dict[str, Any]] = []
    sha_dup_removed = 0
    sha_ann_diffs = 0
    for sha, grp in sha_groups.items():
        if len(grp) > 1:
            sha_dup_removed += len(grp) - 1
            sigs = {tuple(r["doc_boxes"] + r["fld_boxes"]) for r in grp}
            if len(sigs) > 1:
                sha_ann_diffs += 1
        best = max(grp, key=lambda r: (r["total_boxes"], -r["invalid_lines"], r["sharp"], -split_prio[r["sp"]]))
        best["orig_splits"] = {r["sp"] for r in grp}
        uniq_sha.append(best)

    # 2. Cluster into card groups using (base, has_card) and 256-bit dihedral dHash <= 12
    n = len(uniq_sha)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_bh: Dict[Tuple[str, bool], List[int]] = defaultdict(list)
    for i, r in enumerate(uniq_sha):
        by_bh[(r["base"], r["has_card"])].append(i)
    for idxs in by_bh.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    for i in range(n):
        ri = uniq_sha[i]
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            rj = uniq_sha[j]
            if ri["has_card"] != rj["has_card"]:
                continue
            if min(hamming_bytes(ri["d0"], hb) for hb in rj["dihedral"]) <= 12:
                union(i, j)

    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    # 3. Split clusters into train (80%) / val (10%) / test (10%), preserving pure test-only clusters
    rng = random.Random(SEED)
    cluster_list = list(clusters.values())
    front_clusters = [c for c in cluster_list if uniq_sha[c[0]]["has_card"]]
    back_clusters = [c for c in cluster_list if not uniq_sha[c[0]]["has_card"]]

    def assign_splits(clist: List[List[int]]) -> Dict[str, List[List[int]]]:
        pure_test = []
        other = []
        for c in clist:
            orig_sps = set().union(*(uniq_sha[i]["orig_splits"] for i in c))
            if orig_sps == {"test"}:
                pure_test.append(c)
            else:
                other.append(c)
        rng.shuffle(other)
        total_c = len(clist)
        target_test = max(len(pure_test), round(total_c * 0.10))
        target_val = max(1, round(total_c * 0.10))
        need_test = max(0, target_test - len(pure_test))
        test_c = pure_test + other[:need_test]
        val_c = other[need_test : need_test + target_val]
        train_c = other[need_test + target_val :]
        return {"train": train_c, "val": val_c, "test": test_c}

    front_assigned = assign_splits(front_clusters)
    back_assigned = assign_splits(back_clusters)

    split_clusters: Dict[str, List[List[int]]] = {
        sp: front_assigned[sp] + back_assigned[sp] for sp in ["train", "val", "test"]
    }

    # 4. Within val/test keep 1 best representative per cluster; within train deduplicate near-dups (dihedral dHash <= 12)
    near_dup_removed = 0
    selected_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for sp, clist in split_clusters.items():
        for c in clist:
            ordered = sorted(
                (uniq_sha[i] for i in c),
                key=lambda r: (r["total_boxes"], -r["invalid_lines"], r["sharp"]),
                reverse=True,
            )
            if sp in ("val", "test"):
                selected_by_split[sp].append(ordered[0])
                near_dup_removed += len(ordered) - 1
            else:
                kept: List[Dict[str, Any]] = []
                for r in ordered:
                    is_near_dup = any(
                        min(hamming_bytes(r["d0"], hb) for hb in k["dihedral"]) <= 12
                        for k in kept
                    )
                    if is_near_dup:
                        near_dup_removed += 1
                    else:
                        kept.append(r)
                selected_by_split[sp].extend(kept)

    # 5. Materialize datasets/cccd/detection and datasets/cccd/field_detection using hard links
    reset_split_dirs(det_dir, ["train", "val", "test"])
    reset_split_dirs(fld_dir, ["train", "val", "test"])

    det_counts = Counter()
    fld_counts = Counter()
    for sp in ["train", "val", "test"]:
        for idx, r in enumerate(sorted(selected_by_split[sp], key=lambda x: x["name"])):
            out_name = f"cccd_{sp}_{idx:04d}{r['path'].suffix.lower()}"
            out_stem = Path(out_name).stem

            hardlink_or_copy(r["path"], fld_dir / "images" / sp / out_name)
            fld_lines = [f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in r["fld_boxes"]]
            (fld_dir / "labels" / sp / f"{out_stem}.txt").write_text("\n".join(fld_lines) + "\n", encoding="utf-8")
            fld_counts[sp] += 1

            if r["doc_boxes"]:
                hardlink_or_copy(r["path"], det_dir / "images" / sp / out_name)
                det_lines = [f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in r["doc_boxes"]]
                (det_dir / "labels" / sp / f"{out_stem}.txt").write_text("\n".join(det_lines) + "\n", encoding="utf-8")
                det_counts[sp] += 1

    write_yolo_yaml(det_dir, ["cccd_front"])
    write_yolo_yaml(fld_dir, target_field_names)

    stats = {
        "status": "OK",
        "source_images_combined": len(items),
        "corrupt_removed": corrupt_removed,
        "empty_removed": empty_removed,
        "sha256_duplicates_removed": sha_dup_removed,
        "sha256_diff_annotation_groups": sha_ann_diffs,
        "near_dup_and_aug_pruned": near_dup_removed,
        "clusters_total": len(cluster_list),
        "front_clusters": len(front_clusters),
        "back_clusters": len(back_clusters),
        "detection_splits": dict(det_counts),
        "field_detection_splits": dict(fld_counts),
    }
    (METADATA / "cccd_dedup_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def process_gplx() -> Dict[str, Any]:
    """Extract, deduplicate, and split GPLX images from vietnamese_card_roboflow."""
    src_vc = DATASETS / "raw" / "vietnamese_card_roboflow"
    det_dir = DATASETS / "gplx" / "detection"
    fld_dir = DATASETS / "gplx" / "field_detection"

    if not src_vc.exists():
        if (det_dir / "data.yaml").exists() and (fld_dir / "data.yaml").exists():
            return {"status": "ALREADY_ORGANIZED"}
        return {"status": "MISSING_SOURCE"}

    cfg = yaml.safe_load((src_vc / "data.yaml").read_text(encoding="utf-8"))
    src_names: List[str] = cfg["names"]
    nc = len(src_names)

    field_names = [
        "dob",
        "expire_date",
        "id",
        "iday",
        "imonth",
        "iplace",
        "iyear",
        "level",
        "name",
        "nationality",
        "origin_place1",
        "origin_place2",
    ]
    fld_to_id = {n: i for i, n in enumerate(field_names)}

    items: List[Tuple[str, Path]] = []
    for sp in ["train", "valid", "test"]:
        im_dir = src_vc / sp / "images"
        lb_dir = src_vc / sp / "labels"
        if not im_dir.exists():
            continue
        for im in sorted(im_dir.iterdir()):
            if not im.is_file():
                continue
            lb = lb_dir / f"{im.stem}.txt"
            if not lb.exists():
                continue
            cnames = {
                src_names[int(ln.split()[0])]
                for ln in lb.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            }
            if "gplx" in cnames:
                items.append((sp, im))

    def inspect_one(arg: Tuple[str, Path]) -> Dict[str, Any]:
        sp, im = arg
        sha = sha256_file(im)
        try:
            with Image.open(im) as pil:
                pil.load()
                gray = pil.convert("L")
                d0 = compute_dhash256(gray)
                dihedral = compute_dihedral_dhash256(gray)
                sharp = float(cv2.Laplacian(np.asarray(gray, dtype=np.uint8), cv2.CV_64F).var())
        except Exception:
            return {"ok": False, "sp": sp, "path": im, "sha": sha}

        lb = im.parent.parent / "labels" / f"{im.stem}.txt"
        doc_boxes, fld_boxes = [], []
        for raw in lb.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split()
            if not parts:
                continue
            parsed = parse_yolo_line_to_bbox(parts, nc)
            if parsed is None:
                continue
            cid, xc, yc, bw, bh = parsed
            cname = src_names[cid]
            if cname == "gplx":
                doc_boxes.append((0, xc, yc, bw, bh))
            elif cname in fld_to_id:
                fld_boxes.append((fld_to_id[cname], xc, yc, bw, bh))

        return {
            "ok": True,
            "sp": sp,
            "path": im,
            "name": im.name,
            "base": im.name.split(".rf.")[0],
            "sha": sha,
            "d0": d0,
            "dihedral": dihedral,
            "sharp": sharp,
            "doc_boxes": doc_boxes,
            "fld_boxes": fld_boxes,
            "total_boxes": len(doc_boxes) + len(fld_boxes),
        }

    with ThreadPoolExecutor(max_workers=16) as ex:
        inspected = list(ex.map(inspect_one, items))

    valid_rows = [r for r in inspected if r["ok"] and r["doc_boxes"]]

    # Exact SHA-256 dedup
    sha_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in valid_rows:
        sha_groups[r["sha"]].append(r)
    uniq_sha = []
    sha_dup_removed = 0
    for grp in sha_groups.values():
        if len(grp) > 1:
            sha_dup_removed += len(grp) - 1
        best = max(grp, key=lambda r: (r["total_boxes"], r["sharp"]))
        best["orig_splits"] = {r["sp"] for r in grp}
        uniq_sha.append(best)

    # Cluster by base_stem and 256-bit dihedral dHash <= 8
    n = len(uniq_sha)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_base: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(uniq_sha):
        by_base[r["base"]].append(i)
    for idxs in by_base.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    for i in range(n):
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            if min(hamming_bytes(uniq_sha[i]["d0"], hb) for hb in uniq_sha[j]["dihedral"]) <= 8:
                union(i, j)

    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    rng = random.Random(SEED)
    pure_test, other = [], []
    for c in clusters.values():
        orig_sps = set().union(*(uniq_sha[i]["orig_splits"] for i in c))
        if orig_sps == {"test"}:
            pure_test.append(c)
        else:
            other.append(c)
    rng.shuffle(other)
    total_c = len(clusters)
    target_test = max(len(pure_test), round(total_c * 0.10))
    target_val = max(1, round(total_c * 0.10))
    need_test = max(0, target_test - len(pure_test))
    split_clusters = {
        "test": pure_test + other[:need_test],
        "val": other[need_test : need_test + target_val],
        "train": other[need_test + target_val :],
    }

    near_dup_removed = 0
    selected: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for sp, clist in split_clusters.items():
        for c in clist:
            ordered = sorted((uniq_sha[i] for i in c), key=lambda r: (r["total_boxes"], r["sharp"]), reverse=True)
            selected[sp].append(ordered[0])
            near_dup_removed += len(ordered) - 1

    reset_split_dirs(det_dir, ["train", "val", "test"])
    reset_split_dirs(fld_dir, ["train", "val", "test"])
    det_cnt, fld_cnt = Counter(), Counter()
    for sp in ["train", "val", "test"]:
        for idx, r in enumerate(sorted(selected[sp], key=lambda x: x["name"])):
            out_name = f"gplx_{sp}_{idx:04d}{r['path'].suffix.lower()}"
            out_stem = Path(out_name).stem
            hardlink_or_copy(r["path"], det_dir / "images" / sp / out_name)
            (det_dir / "labels" / sp / f"{out_stem}.txt").write_text(
                "\n".join(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in r["doc_boxes"]) + "\n",
                encoding="utf-8",
            )
            det_cnt[sp] += 1
            if r["fld_boxes"]:
                hardlink_or_copy(r["path"], fld_dir / "images" / sp / out_name)
                (fld_dir / "labels" / sp / f"{out_stem}.txt").write_text(
                    "\n".join(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in r["fld_boxes"]) + "\n",
                    encoding="utf-8",
                )
                fld_cnt[sp] += 1

    write_yolo_yaml(det_dir, ["gplx"])
    write_yolo_yaml(fld_dir, field_names)
    stats = {
        "status": "OK",
        "source_images": len(items),
        "sha256_duplicates_removed": sha_dup_removed,
        "near_dup_removed": near_dup_removed,
        "clusters_total": len(clusters),
        "detection_splits": dict(det_cnt),
        "field_detection_splits": dict(fld_cnt),
        "note": "Class 'gplx' annotates the GPLX header/title anchor ('GIAY PHEP LAI XE').",
    }
    (METADATA / "gplx_dedup_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def process_bhyt() -> Dict[str, Any]:
    """Merge BHYT_Dataset v1 (548) and vietnamese_card BHYT subset (520), deduplicate, and split."""
    src_bh = DATASETS / "raw" / "bhyt_dataset_v1"
    src_vc = DATASETS / "raw" / "vietnamese_card_roboflow"
    det_dir = DATASETS / "bhyt" / "detection"
    fld_dir = DATASETS / "bhyt" / "field_detection"

    if not src_bh.exists() and not src_vc.exists():
        if (det_dir / "data.yaml").exists() and (fld_dir / "data.yaml").exists():
            return {"status": "ALREADY_ORGANIZED"}
        return {"status": "MISSING_SOURCE"}

    field_names = ["dob", "expire_date", "gender", "id", "ihos", "iplace", "issue_date", "name"]
    fld_to_id = {n: i for i, n in enumerate(field_names)}

    items: List[Tuple[str, Path, List[str], str]] = []
    if src_bh.exists():
        bh_names = yaml.safe_load((src_bh / "data.yaml").read_text(encoding="utf-8"))["names"]
        for sp in ["train", "valid", "test"]:
            im_dir = src_bh / sp / "images"
            if im_dir.exists():
                for im in sorted(im_dir.iterdir()):
                    if im.is_file():
                        items.append((sp, im, bh_names, "bhyt_v1"))

    if src_vc.exists():
        vc_names = yaml.safe_load((src_vc / "data.yaml").read_text(encoding="utf-8"))["names"]
        for sp in ["train", "valid", "test"]:
            im_dir = src_vc / sp / "images"
            lb_dir = src_vc / sp / "labels"
            if not im_dir.exists():
                continue
            for im in sorted(im_dir.iterdir()):
                if not im.is_file():
                    continue
                lb = lb_dir / f"{im.stem}.txt"
                if not lb.exists():
                    continue
                cnames = {vc_names[int(ln.split()[0])] for ln in lb.read_text(encoding="utf-8").splitlines() if ln.strip()}
                if "bhyt" in cnames:
                    items.append((sp, im, vc_names, "vc_bhyt"))

    def inspect_one(arg: Tuple[str, Path, List[str], str]) -> Dict[str, Any]:
        sp, im, src_names, origin = arg
        nc = len(src_names)
        sha = sha256_file(im)
        try:
            with Image.open(im) as pil:
                pil.load()
                w, h = pil.size
                gray = pil.convert("L")
                d0 = compute_dhash256(gray)
                sharp = float(cv2.Laplacian(np.asarray(gray, dtype=np.uint8), cv2.CV_64F).var())
        except Exception:
            return {"ok": False, "sp": sp, "path": im, "sha": sha, "origin": origin}

        lb = im.parent.parent / "labels" / f"{im.stem}.txt"
        doc_boxes, fld_boxes = [], []
        for raw in lb.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split()
            if not parts:
                continue
            parsed = parse_yolo_line_to_bbox(parts, nc)
            if parsed is None:
                continue
            cid, xc, yc, bw, bh = parsed
            cname = src_names[cid]
            if cname.lower() == "bhyt":
                doc_boxes.append((0, xc, yc, bw, bh))
            elif cname in fld_to_id:
                fld_boxes.append((fld_to_id[cname], xc, yc, bw, bh))

        # Quality preference: bhyt_v1 (un-stretched tight crop, clearer text) > vc_bhyt (640x640 stretched)
        origin_prio = 1 if origin == "bhyt_v1" else 0
        return {
            "ok": True,
            "sp": sp,
            "origin": origin,
            "origin_prio": origin_prio,
            "path": im,
            "name": im.name,
            "base": im.name.split(".rf.")[0],
            "sha": sha,
            "d0": d0,
            "sharp": sharp,
            "doc_boxes": doc_boxes,
            "fld_boxes": fld_boxes,
            "total_boxes": len(doc_boxes) + len(fld_boxes),
        }

    with ThreadPoolExecutor(max_workers=16) as ex:
        inspected = list(ex.map(inspect_one, items))

    valid_rows = [r for r in inspected if r["ok"] and r["doc_boxes"]]

    # 1. Exact SHA-256 dedup
    sha_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in valid_rows:
        sha_groups[r["sha"]].append(r)
    uniq_sha = []
    sha_dup_removed = 0
    for grp in sha_groups.values():
        if len(grp) > 1:
            sha_dup_removed += len(grp) - 1
        best = max(grp, key=lambda r: (r["origin_prio"], r["total_boxes"], r["sharp"]))
        best["orig_splits"] = {r["sp"] for r in grp}
        uniq_sha.append(best)

    # 2. Group by base_stem across both sources (keeps 147+ shared stems together),
    #    plus exact 256-bit dHash match within bhyt_v1 (note: vc_bhyt shares synthetic background templates so don't merge different stems in vc_bhyt by dHash).
    n = len(uniq_sha)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_base: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(uniq_sha):
        by_base[r["base"]].append(i)
    for idxs in by_base.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    by_bh_d0: Dict[bytes, List[int]] = defaultdict(list)
    for i, r in enumerate(uniq_sha):
        if r["origin"] == "bhyt_v1":
            by_bh_d0[r["d0"]].append(i)
    for idxs in by_bh_d0.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    # Keep 1 best representative per card cluster (prefers bhyt_v1 over vc_bhyt for shared stems)
    cross_and_near_removed = 0
    reps = []
    for c in clusters.values():
        ordered = sorted(
            (uniq_sha[i] for i in c),
            key=lambda r: (r["origin_prio"], r["total_boxes"], r["sharp"]),
            reverse=True,
        )
        best = ordered[0]
        best["cluster_orig_splits"] = set().union(*(uniq_sha[i]["orig_splits"] for i in c))
        reps.append(best)
        cross_and_near_removed += len(ordered) - 1

    # Split 80% train / 10% val / 10% test (seed=42), preserving pure test-only clusters from vc_bhyt
    rng = random.Random(SEED)
    pure_test = [r for r in reps if r["cluster_orig_splits"] == {"test"}]
    other = [r for r in reps if r["cluster_orig_splits"] != {"test"}]
    rng.shuffle(other)
    total_r = len(reps)
    target_test = max(len(pure_test), round(total_r * 0.10))
    target_val = round(total_r * 0.10)
    need_test = max(0, target_test - len(pure_test))
    splits = {
        "test": pure_test + other[:need_test],
        "val": other[need_test : need_test + target_val],
        "train": other[need_test + target_val :],
    }

    reset_split_dirs(det_dir, ["train", "val", "test"])
    reset_split_dirs(fld_dir, ["train", "val", "test"])
    det_cnt, fld_cnt = Counter(), Counter()
    origin_cnt = Counter()
    for sp, rows in splits.items():
        for idx, r in enumerate(sorted(rows, key=lambda x: x["name"])):
            out_name = f"bhyt_{sp}_{idx:04d}{r['path'].suffix.lower()}"
            out_stem = Path(out_name).stem
            origin_cnt[r["origin"]] += 1
            hardlink_or_copy(r["path"], det_dir / "images" / sp / out_name)
            (det_dir / "labels" / sp / f"{out_stem}.txt").write_text(
                "\n".join(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in r["doc_boxes"]) + "\n",
                encoding="utf-8",
            )
            det_cnt[sp] += 1
            if r["fld_boxes"]:
                hardlink_or_copy(r["path"], fld_dir / "images" / sp / out_name)
                (fld_dir / "labels" / sp / f"{out_stem}.txt").write_text(
                    "\n".join(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in r["fld_boxes"]) + "\n",
                    encoding="utf-8",
                )
                fld_cnt[sp] += 1

    write_yolo_yaml(det_dir, ["bhyt"])
    write_yolo_yaml(fld_dir, field_names)
    stats = {
        "status": "OK",
        "source_images_combined": len(items),
        "sha256_duplicates_removed": sha_dup_removed,
        "cross_dataset_and_near_dup_removed": cross_and_near_removed,
        "unique_cards_total": len(reps),
        "source_breakdown": dict(origin_cnt),
        "detection_splits": dict(det_cnt),
        "field_detection_splits": dict(fld_cnt),
        "note": "Class 'bhyt' annotates the BHYT header/title anchor ('BAO HIEM Y TE'). Shared card stems between bhyt_dataset_v1 and vietnamese_card were deduplicated keeping the higher-quality un-stretched crop.",
    }
    (METADATA / "bhyt_dedup_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def process_kie() -> Dict[str, Any]:
    """Organize BIO NER datasets into cccd/kie, gplx/kie, hc/kie, and shared/synthetic_mockups/kie."""
    results = {}

    # 1. VietNerm CCCD -> datasets/cccd/kie
    cccd_dst = DATASETS / "cccd" / "kie"
    src_cccd_proc = DATASETS / "processed" / "information_extraction" / "vietnerm_cccd"
    src_cccd_raw = DATASETS / "raw" / "vietnerm_cccd"
    if (src_cccd_raw / "train.json").exists():
        cccd_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_cccd_raw / "labels.json", cccd_dst / "labels.json")
        sp_cnt = {}
        for sp in ["train", "test"]:
            raw = json.loads((src_cccd_raw / f"{sp}.json").read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "data" in raw:
                raw = raw["data"]
            with open(cccd_dst / f"{sp}.jsonl", "w", encoding="utf-8") as f:
                for idx, row in enumerate(raw):
                    f.write(json.dumps({"id": f"vietnerm_cccd_{sp}_{idx:05d}", "tokens": row["tokens"], "ner_tags": row["ner_tags"]}, ensure_ascii=False) + "\n")
            sp_cnt[sp] = len(raw)
        results["cccd_kie"] = sp_cnt
    elif (src_cccd_proc / "train.jsonl").exists():
        cccd_dst.mkdir(parents=True, exist_ok=True)
        for fn in ["labels.json", "train.jsonl", "test.jsonl"]:
            if (src_cccd_proc / fn).exists():
                shutil.copy2(src_cccd_proc / fn, cccd_dst / fn)
        results["cccd_kie"] = "COPIED_FROM_PROCESSED"
    elif (cccd_dst / "train.jsonl").exists():
        results["cccd_kie"] = "ALREADY_ORGANIZED"

    # 2. VietNerm GPLX -> datasets/gplx/kie
    gplx_dst = DATASETS / "gplx" / "kie"
    src_gplx = NEW_FOLDER / "vietnerm-gplx-dataset"
    if (src_gplx / "train.json").exists():
        gplx_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_gplx / "labels.json", gplx_dst / "labels.json")
        sp_cnt = {}
        for sp in ["train", "test"]:
            raw = json.loads((src_gplx / f"{sp}.json").read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "data" in raw:
                raw = raw["data"]
            with open(gplx_dst / f"{sp}.jsonl", "w", encoding="utf-8") as f:
                for idx, row in enumerate(raw):
                    f.write(json.dumps({"id": f"vietnerm_gplx_{sp}_{idx:05d}", "tokens": row["tokens"], "ner_tags": row["ner_tags"]}, ensure_ascii=False) + "\n")
            sp_cnt[sp] = len(raw)
        results["gplx_kie"] = sp_cnt
    elif (gplx_dst / "train.jsonl").exists():
        results["gplx_kie"] = "ALREADY_ORGANIZED"

    # 3. Synthetic NER -> split passport to hc/kie, cancuoc/cmnd to shared/synthetic_mockups/kie
    src_syn_ner = DATASETS / "processed" / "information_extraction" / "synthetic_ner"
    if (src_syn_ner / "train.jsonl").exists():
        hc_kie = DATASETS / "hc" / "kie"
        syn_kie = DATASETS / "shared" / "synthetic_mockups" / "kie"
        hc_kie.mkdir(parents=True, exist_ok=True)
        syn_kie.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_syn_ner / "labels.json", hc_kie / "labels.json")
        shutil.copy2(src_syn_ner / "labels.json", syn_kie / "labels.json")
        hc_cnt, syn_cnt = Counter(), Counter()
        for src_sp, dst_sp in [("train", "train"), ("valid", "val"), ("test", "test")]:
            fp = src_syn_ner / f"{src_sp}.jsonl"
            if not fp.exists():
                continue
            rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            hc_rows = [r for r in rows if r.get("doc_type") == "passport"]
            other_rows = [r for r in rows if r.get("doc_type") != "passport"]
            (hc_kie / f"{dst_sp}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in hc_rows) + "\n", encoding="utf-8")
            (syn_kie / f"{dst_sp}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in other_rows) + "\n", encoding="utf-8")
            hc_cnt[dst_sp] = len(hc_rows)
            syn_cnt[dst_sp] = len(other_rows)
        results["hc_kie"] = dict(hc_cnt)
        results["synthetic_mockups_kie"] = dict(syn_cnt)

    return results


def order_corners_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float64)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def process_hc() -> Dict[str, Any]:
    """Organize Passport detection, segmentation, corner_detection, field_detection, and MRZ recognition."""
    res: Dict[str, Any] = {}

    # 1. Passport detection + segmentation + corner detection from passport_segmentation
    hc_det = DATASETS / "hc" / "detection"
    hc_seg = DATASETS / "hc" / "segmentation"
    hc_cor = DATASETS / "hc" / "corner_detection"
    raw_pseg = DATASETS / "raw" / "passport_segmentation" / "data"

    if raw_pseg.exists() and list(raw_pseg.glob("*.parquet")):
        reset_split_dirs(hc_det, ["train", "val", "test"])
        reset_split_dirs(hc_seg, ["train", "val", "test"])
        reset_split_dirs(hc_cor, ["train", "val", "test"])

        samples = []
        for pf in sorted(raw_pseg.glob("*.parquet")):
            tbl = pq.read_table(pf)
            for i in range(tbl.num_rows):
                im_bytes = tbl["image"][i].as_py()["bytes"]
                w = int(tbl["width"][i].as_py())
                h = int(tbl["height"][i].as_py())
                shapes = tbl["shapes"][i].as_py()
                poly_pts = None
                for stype, pts, z in zip(shapes["type"], shapes["points"], shapes["z_order"]):
                    if stype == ["polygon"] and z == -1 and len(pts) >= 3:
                        poly_pts = [(min(max(x / w, 0.0), 1.0), min(max(y / h, 0.0), 1.0)) for x, y in pts]
                        break
                if poly_pts is not None:
                    samples.append((im_bytes, poly_pts))

        idxs = list(range(len(samples)))
        rng = random.Random(SEED)
        rng.shuffle(idxs)
        n_tr = round(len(idxs) * 0.80)
        n_va = max(1, round(len(idxs) * 0.10))
        sp_map = {}
        for pos, idx in enumerate(idxs):
            sp_map[idx] = "train" if pos < n_tr else ("val" if pos < n_tr + n_va else "test")

        cnt = Counter()
        for idx, (im_bytes, poly_pts) in enumerate(samples):
            sp = sp_map[idx]
            fname = f"passport_{idx:04d}.jpg"
            stem = f"passport_{idx:04d}"
            arr = np.frombuffer(im_bytes, dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if im is None:
                continue
            det_im_path = hc_det / "images" / sp / fname
            cv2.imwrite(str(det_im_path), im)
            hardlink_or_copy(det_im_path, hc_seg / "images" / sp / fname)

            xs = [p[0] for p in poly_pts]
            ys = [p[1] for p in poly_pts]
            xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
            xc, yc, bw, bh = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0, xmax - xmin, ymax - ymin

            (hc_det / "labels" / sp / f"{stem}.txt").write_text(
                f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8"
            )
            poly_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in poly_pts)
            (hc_seg / "labels" / sp / f"{stem}.txt").write_text(f"0 {poly_str}\n", encoding="utf-8")

            if len(poly_pts) == 4:
                ordered = order_corners_tl_tr_br_bl(np.array(poly_pts, dtype=np.float64))
                hardlink_or_copy(det_im_path, hc_cor / "images" / sp / fname)
                kpts = " ".join(f"{x:.6f} {y:.6f} 2" for x, y in ordered)
                (hc_cor / "labels" / sp / f"{stem}.txt").write_text(
                    f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {kpts}\n", encoding="utf-8"
                )
            cnt[sp] += 1

        write_yolo_yaml(hc_det, ["passport_info_page"])
        write_yolo_yaml(hc_seg, ["passport_info_page"])
        write_yolo_yaml(hc_cor, ["passport_info_page"], extra={"kpt_shape": [4, 3], "flip_idx": [1, 0, 3, 2]})
        res["hc_detection_seg_corner"] = dict(cnt)
    elif (hc_det / "data.yaml").exists():
        res["hc_detection_seg_corner"] = "ALREADY_ORGANIZED"

    # 2. Passport field detection from datasets/raw/passport_detection
    hc_fld = DATASETS / "hc" / "field_detection"
    raw_pfld = DATASETS / "raw" / "passport_detection"
    field_names = ["fullname", "nationality", "pob", "dob", "sex", "cmnd", "passportid", "nameid", "passportid2"]

    if raw_pfld.exists() and (raw_pfld / "synthetic_passports").exists():
        reset_split_dirs(hc_fld, ["train", "val", "test"])
        img_dir = raw_pfld / "synthetic_passports"
        lbl_dir = raw_pfld / "labels"
        matched = sorted(p.stem for p in img_dir.glob("*.jpg") if (lbl_dir / f"{p.stem}.txt").exists())

        # Load transcriptions from labels.txt
        trans_map: Dict[str, Any] = {}
        ltxt = img_dir / "labels.txt"
        if ltxt.exists():
            for ln in ltxt.read_text(encoding="utf-8").splitlines()[1:]:
                if "|" not in ln:
                    continue
                p_str, fields_json = ln.split("|", 1)
                stem_k = Path(p_str).stem
                try:
                    trans_map[stem_k] = json.loads(fields_json)
                except Exception:
                    pass

        rng = random.Random(SEED)
        shuffled = list(matched)
        rng.shuffle(shuffled)
        n_tr = round(len(shuffled) * 0.80)
        n_va = round(len(shuffled) * 0.10)
        splits = {
            "train": shuffled[:n_tr],
            "val": shuffled[n_tr : n_tr + n_va],
            "test": shuffled[n_tr + n_va :],
        }

        cnt = Counter()
        trans_out = []
        for sp, stems in splits.items():
            for stem in stems:
                im_src = img_dir / f"{stem}.jpg"
                lb_src = lbl_dir / f"{stem}.txt"
                with Image.open(im_src) as pil:
                    w, h = pil.size
                out_lines = []
                for raw in lb_src.read_text(encoding="utf-8").splitlines():
                    parts = raw.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(parts[0])
                    coords = [float(v) for v in parts[1:5]]
                    if max(coords) <= 1.0:
                        xc, yc, bw, bh = coords
                    else:
                        x1, y1, x2, y2 = coords
                        xc = ((x1 + x2) / 2.0) / w
                        yc = ((y1 + y2) / 2.0) / h
                        bw = (x2 - x1) / w
                        bh = (y2 - y1) / h
                    parsed = parse_yolo_line_to_bbox([str(cid), str(xc), str(yc), str(bw), str(bh)], len(field_names))
                    if parsed is not None:
                        _, pxc, pyc, pbw, pbh = parsed
                        out_lines.append(f"{cid} {pxc:.6f} {pyc:.6f} {pbw:.6f} {pbh:.6f}")
                if not out_lines:
                    continue
                hardlink_or_copy(im_src, hc_fld / "images" / sp / f"{stem}.jpg")
                (hc_fld / "labels" / sp / f"{stem}.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
                if stem in trans_map:
                    trans_out.append({"split": sp, "image": f"images/{sp}/{stem}.jpg", "fields": trans_map[stem]})
                cnt[sp] += 1

        write_yolo_yaml(hc_fld, field_names)
        if trans_out:
            (hc_fld / "field_transcriptions.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in trans_out) + "\n", encoding="utf-8"
            )
        res["hc_field_detection"] = dict(cnt)
    elif (hc_fld / "data.yaml").exists():
        res["hc_field_detection"] = "ALREADY_ORGANIZED"

    # 3. MRZ recognition from datasets/raw/mrz_detection
    hc_rec = DATASETS / "hc" / "recognition"
    raw_mrz = DATASETS / "raw" / "mrz_detection"
    if raw_mrz.exists() and (raw_mrz / "annotations.xml").exists():
        (hc_rec / "images").mkdir(parents=True, exist_ok=True)
        for box_img in sorted((raw_mrz / "boxes").glob("*.png")):
            hardlink_or_copy(box_img, hc_rec / "images" / box_img.name)
        shutil.copy2(raw_mrz / "annotations.xml", hc_rec / "annotations.xml")
        tree = ET.parse(raw_mrz / "annotations.xml")
        records = []
        gt_lines = []
        for img_el in tree.getroot().findall(".//image"):
            img_name = img_el.attrib.get("name", "")
            for b_idx, box_el in enumerate(img_el.findall("box")):
                attr = box_el.find("attribute[@name='text']")
                txt = (attr.text or "").strip() if attr is not None else ""
                records.append(
                    {
                        "source_image": img_name,
                        "box_index": b_idx,
                        "xtl": float(box_el.attrib.get("xtl", 0)),
                        "ytl": float(box_el.attrib.get("ytl", 0)),
                        "xbr": float(box_el.attrib.get("xbr", 0)),
                        "ybr": float(box_el.attrib.get("ybr", 0)),
                        "text": txt,
                    }
                )
                if txt:
                    gt_lines.append(f"{img_name}#{b_idx}\t{txt}")
        (hc_rec / "mrz_annotations.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        (hc_rec / "gt.txt").write_text("\n".join(gt_lines) + ("\n" if gt_lines else ""), encoding="utf-8")
        res["hc_recognition"] = {"boxes": len(list((hc_rec / "images").glob("*.png"))), "xml_records": len(records)}
    elif (hc_rec / "gt.txt").exists():
        res["hc_recognition"] = "ALREADY_ORGANIZED"

    return res


def process_shared() -> Dict[str, Any]:
    """Organize VinText, MIDV-500, and existing synthetic mockups into datasets/shared/."""
    res: Dict[str, Any] = {}

    # 1. VinText -> datasets/shared/vintext/{detection, recognition}
    v_src = NEW_FOLDER / "vintext" / "vietnamese"
    v_det = DATASETS / "shared" / "vintext" / "detection"
    v_rec = DATASETS / "shared" / "vintext" / "recognition"
    if v_src.exists():
        split_map = {"train": "train_images", "val": "test_image", "test": "unseen_test_images"}
        det_stats = {}
        for sp, folder in split_map.items():
            im_dst_dir = v_det / "images" / sp
            im_dst_dir.mkdir(parents=True, exist_ok=True)
            out_lines = []
            for im in sorted((v_src / folder).glob("*")):
                hardlink_or_copy(im, im_dst_dir / im.name)
                stem = im.stem[2:] if im.stem.startswith("im") else im.stem
                lp = v_src / "labels" / f"gt_{int(stem)}.txt"
                if not lp.exists():
                    continue
                ann_list = []
                for raw in lp.read_text(encoding="utf-8").splitlines():
                    if not raw.strip():
                        continue
                    parts = raw.split(",", 8)
                    if len(parts) < 9:
                        continue
                    coords = [int(v) for v in parts[:8]]
                    pts = [[coords[0], coords[1]], [coords[2], coords[3]], [coords[4], coords[5]], [coords[6], coords[7]]]
                    ann_list.append({"transcription": parts[8].strip(), "points": pts})
                out_lines.append(f"images/{sp}/{im.name}\t{json.dumps(ann_list, ensure_ascii=False)}")
            (v_det / f"{sp}_det.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            det_stats[sp] = len(out_lines)
        res["vintext_detection"] = det_stats

    old_vrec = DATASETS / "processed" / "text_recognition" / "vintext"
    if old_vrec.exists() and not (v_rec / "crop_stats.json").exists():
        v_rec.mkdir(parents=True, exist_ok=True)
        for src_sp, dst_sp in [("train", "train"), ("valid", "val"), ("test", "test")]:
            sp_src = old_vrec / src_sp
            sp_dst = v_rec / dst_sp
            if sp_src.exists() and not sp_dst.exists():
                shutil.move(str(sp_src), str(sp_dst))
        if (old_vrec / "crop_stats.json").exists():
            shutil.move(str(old_vrec / "crop_stats.json"), str(v_rec / "crop_stats.json"))
        res["vintext_recognition"] = "MOVED_42868_CROPS"
    elif (v_rec / "crop_stats.json").exists():
        res["vintext_recognition"] = "ALREADY_ORGANIZED"

    # 2. MIDV-500 -> datasets/shared/midv500/{segmentation, corner_detection}
    midv_seg = DATASETS / "shared" / "midv500" / "segmentation"
    midv_cor = DATASETS / "shared" / "midv500" / "corner_detection"
    old_midv_seg = DATASETS / "processed" / "document_segmentation" / "midv500_hf"
    old_midv_cor = DATASETS / "processed" / "corner_detection" / "midv500_hf_4corner"
    if old_midv_seg.exists() and not (midv_seg / "data.yaml").exists():
        reset_split_dirs(midv_seg, ["train", "val"])
        reset_split_dirs(midv_cor, ["train", "val"])
        seg_cnt, cor_cnt = Counter(), Counter()
        for src_sp, dst_sp in [("train", "train"), ("valid", "val")]:
            for im in sorted((old_midv_seg / src_sp / "images").glob("*")):
                hardlink_or_copy(im, midv_seg / "images" / dst_sp / im.name)
                lb = old_midv_seg / src_sp / "labels" / f"{im.stem}.txt"
                if lb.exists():
                    shutil.copy2(lb, midv_seg / "labels" / dst_sp / lb.name)
                seg_cnt[dst_sp] += 1
            if (old_midv_cor / src_sp / "images").exists():
                for im in sorted((old_midv_cor / src_sp / "images").glob("*")):
                    hardlink_or_copy(midv_seg / "images" / dst_sp / im.name, midv_cor / "images" / dst_sp / im.name)
                    lb = old_midv_cor / src_sp / "labels" / f"{im.stem}.txt"
                    if lb.exists():
                        shutil.copy2(lb, midv_cor / "labels" / dst_sp / lb.name)
                    cor_cnt[dst_sp] += 1
        write_yolo_yaml(midv_seg, ["idcard"], has_test=False)
        write_yolo_yaml(midv_cor, ["idcard"], extra={"kpt_shape": [4, 3], "flip_idx": [1, 0, 3, 2]}, has_test=False)
        res["midv500"] = {"segmentation": dict(seg_cnt), "corner_detection": dict(cor_cnt)}
    elif (midv_seg / "data.yaml").exists():
        res["midv500"] = "ALREADY_ORGANIZED"

    # 3. Existing watermarked mockups -> datasets/shared/synthetic_mockups/
    syn_dst = DATASETS / "shared" / "synthetic_mockups"
    old_syn_det = DATASETS / "processed" / "document_detection" / "synthetic_vn_docs"
    old_syn_seg = DATASETS / "processed" / "document_segmentation" / "synthetic_vn_docs"
    old_syn_cor = DATASETS / "processed" / "corner_detection" / "synthetic_vn_docs"
    old_syn_cls = DATASETS / "processed" / "document_classification" / "synthetic_vn_docs"
    if old_syn_det.exists() and not (syn_dst / "detection" / "data.yaml").exists():
        for task, src_t in [("detection", old_syn_det), ("segmentation", old_syn_seg), ("corner_detection", old_syn_cor)]:
            if not src_t.exists():
                continue
            t_dst = syn_dst / task
            reset_split_dirs(t_dst, ["train", "val", "test"])
            for src_sp, dst_sp in [("train", "train"), ("valid", "val"), ("test", "test")]:
                for im in sorted((src_t / src_sp / "images").glob("*")):
                    # Share physical image across detection/segmentation/corner_detection via hard link
                    if task == "detection":
                        shutil.copy2(im, t_dst / "images" / dst_sp / im.name)
                    else:
                        hardlink_or_copy(syn_dst / "detection" / "images" / dst_sp / im.name, t_dst / "images" / dst_sp / im.name)
                    lb = src_t / src_sp / "labels" / f"{im.stem}.txt"
                    if lb.exists():
                        shutil.copy2(lb, t_dst / "labels" / dst_sp / lb.name)
            orig_cfg = yaml.safe_load((src_t / "data.yaml").read_text(encoding="utf-8"))
            extra = {k: orig_cfg[k] for k in ["kpt_shape", "flip_idx"] if k in orig_cfg}
            write_yolo_yaml(t_dst, orig_cfg["names"], extra=extra)
        if old_syn_cls.exists():
            cls_dst = syn_dst / "classification"
            for src_sp, dst_sp in [("train", "train"), ("valid", "val"), ("test", "test")]:
                if not (old_syn_cls / src_sp).exists():
                    continue
                for cls_dir in sorted((old_syn_cls / src_sp).iterdir()):
                    if cls_dir.is_dir():
                        for im in sorted(cls_dir.glob("*")):
                            src_det_im = syn_dst / "detection" / "images" / dst_sp / im.name
                            hardlink_or_copy(src_det_im if src_det_im.exists() else im, cls_dst / dst_sp / cls_dir.name / im.name)
        raw_syn = DATASETS / "raw" / "synthetic_vn_docs"
        if (raw_syn / "metadata.jsonl").exists():
            shutil.copy2(raw_syn / "metadata.jsonl", syn_dst / "metadata.jsonl")
        if (raw_syn / "README.md").exists():
            shutil.copy2(raw_syn / "README.md", syn_dst / "README.md")
        res["synthetic_mockups"] = "MOVED_240_WATERMARKED_MOCKUPS"
    elif (syn_dst / "detection" / "data.yaml").exists():
        res["synthetic_mockups"] = "ALREADY_ORGANIZED"

    return res


def cleanup_redundant_dirs() -> Dict[str, Any]:
    """Remove old datasets/processed and redundant datasets/raw only after verifying target layout."""
    removed = []
    checks = [
        (DATASETS / "cccd" / "detection" / "data.yaml").exists(),
        (DATASETS / "cccd" / "field_detection" / "data.yaml").exists(),
        (DATASETS / "cccd" / "kie" / "train.jsonl").exists(),
        (DATASETS / "gplx" / "detection" / "data.yaml").exists(),
        (DATASETS / "gplx" / "field_detection" / "data.yaml").exists(),
        (DATASETS / "gplx" / "kie" / "train.jsonl").exists(),
        (DATASETS / "bhyt" / "detection" / "data.yaml").exists(),
        (DATASETS / "bhyt" / "field_detection" / "data.yaml").exists(),
        (DATASETS / "hc" / "detection" / "data.yaml").exists(),
        (DATASETS / "hc" / "field_detection" / "data.yaml").exists(),
        (DATASETS / "hc" / "recognition" / "gt.txt").exists(),
        (DATASETS / "hc" / "kie" / "train.jsonl").exists(),
        (DATASETS / "shared" / "vintext" / "detection" / "train_det.txt").exists(),
        (DATASETS / "shared" / "vintext" / "recognition" / "crop_stats.json").exists(),
        (DATASETS / "shared" / "midv500" / "segmentation" / "data.yaml").exists(),
        (DATASETS / "shared" / "synthetic_mockups" / "detection" / "data.yaml").exists(),
    ]
    if not all(checks):
        return {"status": "SKIPPED_VERIFICATION_INCOMPLETE", "checks": checks}

    for old_dir in [DATASETS / "processed", DATASETS / "raw"]:
        if old_dir.exists():
            shutil.rmtree(old_dir)
            removed.append(str(old_dir.relative_to(ROOT)).replace("\\", "/"))
    return {"status": "OK", "removed": removed}


def main() -> None:
    prepare_empty_structure()
    summary = {
        "cccd": process_cccd(),
        "gplx": process_gplx(),
        "bhyt": process_bhyt(),
        "kie": process_kie(),
        "hc": process_hc(),
        "shared": process_shared(),
        "cleanup_redundant": cleanup_redundant_dirs(),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
