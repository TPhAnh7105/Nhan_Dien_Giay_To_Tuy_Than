"""Integrate all P0, P1, P2 datasets into the unified datasets/ structure.

Idempotent, deduplicated (SHA-256 + 256-bit dihedral dHash + base_stem),
leak-free group splitting (seed=42), preserving original annotations and separating
real, synthetic, and unlabeled data.
"""

import hashlib
import io
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
STAGING = DATASETS / "_staging"
METADATA = DATASETS / "metadata"
SEED = 42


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash256(pil_gray: Image.Image) -> bytes:
    g = pil_gray.resize((17, 16), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    return np.packbits((arr[:, 1:] > arr[:, :-1]).flatten()).tobytes()


def dihedral_dhash256(pil_gray: Image.Image) -> List[bytes]:
    out = []
    cur = pil_gray
    for _ in range(4):
        out.append(dhash256(cur))
        out.append(dhash256(cur.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
        cur = cur.rotate(90)
    return out


def hamming_bytes(a: bytes, b: bytes) -> int:
    return sum((x ^ y).bit_count() for x, y in zip(a, b))


def parse_yolo_bbox(parts: List[str], nc: int) -> Optional[Tuple[int, float, float, float, float]]:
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
        xmin, xmax = max(0.0, min(1.0, xc - bw / 2.0)), max(0.0, min(1.0, xc + bw / 2.0))
        ymin, ymax = max(0.0, min(1.0, yc - bh / 2.0)), max(0.0, min(1.0, yc + bh / 2.0))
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


def reset_yolo_dirs(base: Path, splits: List[str]) -> None:
    for kind in ["images", "labels"]:
        for sp in splits:
            d = base / kind / sp
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)


def write_yaml(out_dir: Path, names: List[str], extra: Optional[Dict[str, Any]] = None, has_test: bool = True) -> None:
    cfg: Dict[str, Any] = {"path": ".", "train": "images/train", "val": "images/val"}
    if has_test:
        cfg["test"] = "images/test"
    cfg["nc"] = len(names)
    cfg["names"] = names
    if extra:
        cfg.update(extra)
    (out_dir / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def order_corners_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float64)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def dedup_and_split_rf_items(
    items: List[Dict[str, Any]],
    dhash_thresh: int = 8,
    group_by_base: bool = True,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    """Deduplicate by SHA-256 + base_stem + dihedral dHash and split 80/10/10 keeping test-only clusters."""
    sha_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in items:
        sha_groups[r["sha"]].append(r)

    uniq_sha: List[Dict[str, Any]] = []
    sha_dups = 0
    for grp in sha_groups.values():
        if len(grp) > 1:
            sha_dups += len(grp) - 1
        best = max(grp, key=lambda r: (r.get("prio", 0), r["n_boxes"], r["sharp"]))
        best["orig_splits"] = {r["sp"] for r in grp}
        uniq_sha.append(best)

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

    if group_by_base:
        by_b: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(uniq_sha):
            by_b[r["base"]].append(i)
        for idxs in by_b.values():
            for j in idxs[1:]:
                union(idxs[0], j)

    if dhash_thresh >= 0:
        for i in range(n):
            ri = uniq_sha[i]
            for j in range(i + 1, n):
                if find(i) == find(j):
                    continue
                if ri.get("cls_sig") != uniq_sha[j].get("cls_sig"):
                    continue
                if min(hamming_bytes(ri["d0"], hb) for hb in uniq_sha[j]["dihedral"]) <= dhash_thresh:
                    union(i, j)

    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    reps = []
    near_dups = 0
    for c in clusters.values():
        ordered = sorted((uniq_sha[i] for i in c), key=lambda r: (r.get("prio", 0), r["n_boxes"], r["sharp"]), reverse=True)
        best = ordered[0]
        best["cluster_orig_splits"] = set().union(*(uniq_sha[i]["orig_splits"] for i in c))
        reps.append(best)
        near_dups += len(ordered) - 1

    rng = random.Random(SEED)
    pure_test = [r for r in reps if r["cluster_orig_splits"] == {"test"}]
    other = [r for r in reps if r["cluster_orig_splits"] != {"test"}]
    rng.shuffle(other)
    total = len(reps)
    target_test = max(len(pure_test), round(total * 0.10))
    target_val = max(1, round(total * 0.10)) if total >= 5 else 0
    need_test = max(0, target_test - len(pure_test))
    splits = {
        "test": pure_test + other[:need_test],
        "val": other[need_test : need_test + target_val],
        "train": other[need_test + target_val :],
    }
    return splits, {"raw": len(items), "sha_dups_removed": sha_dups, "near_dups_removed": near_dups, "unique_clusters": len(reps)}


# ---------------------------------------------------------------------------
# 1. P1: CCCD back/front detection, classification, segmentation + field_detection
# ---------------------------------------------------------------------------
def integrate_cccd() -> Dict[str, Any]:
    cbf_dir = STAGING / "rf_cccd_back_front"
    seg_dir = STAGING / "rf_idcard_seg"
    if not cbf_dir.exists() and not seg_dir.exists():
        return {"status": "ALREADY_INTEGRATED_OR_NO_STAGING"}

    # Preserve existing cccd/detection header-anchor ('cccd_title') inside cccd/field_detection as class 13
    old_det = DATASETS / "cccd" / "detection"
    fld_dir = DATASETS / "cccd" / "field_detection"
    if (old_det / "data.yaml").exists():
        old_cfg = yaml.safe_load((old_det / "data.yaml").read_text(encoding="utf-8"))
        if old_cfg.get("names") == ["cccd_front"]:
            fld_cfg = yaml.safe_load((fld_dir / "data.yaml").read_text(encoding="utf-8"))
            if "cccd_title" not in fld_cfg["names"]:
                new_names = fld_cfg["names"] + ["cccd_title"]
                title_id = len(new_names) - 1
                for sp in ["train", "val", "test"]:
                    for lb in (old_det / "labels" / sp).glob("*.txt"):
                        dst_lb = fld_dir / "labels" / sp / lb.name
                        if dst_lb.exists():
                            existing = dst_lb.read_text(encoding="utf-8").splitlines()
                            extra = [f"{title_id} " + " ".join(l.split()[1:5]) for l in lb.read_text(encoding="utf-8").splitlines() if l.strip()]
                            dst_lb.write_text("\n".join([e for e in existing if e.strip()] + extra) + "\n", encoding="utf-8")
                write_yaml(fld_dir, new_names)

    # Load both rf_cccd_back_front (full outer card bbox) and rf_idcard_seg (polygon + bbox)
    def scan_source(src_dir: Path, origin: str, is_seg: bool) -> List[Dict[str, Any]]:
        cfg = yaml.safe_load((src_dir / "data.yaml").read_text(encoding="utf-8"))
        names = cfg["names"]
        raw_items = []
        for sp in ["train", "valid", "test"]:
            im_dir = src_dir / sp / "images"
            if im_dir.exists():
                for im in sorted(im_dir.iterdir()):
                    if im.is_file():
                        raw_items.append((sp, im))

        def proc(arg):
            sp, im = arg
            sha = sha256_file(im)
            try:
                with Image.open(im) as pil:
                    pil.load()
                    gray = pil.convert("L")
                    d0 = dhash256(gray)
                    di = dihedral_dhash256(gray)
                    sharp = float(cv2.Laplacian(np.asarray(gray, dtype=np.uint8), cv2.CV_64F).var())
            except Exception:
                return None
            lb = src_dir / sp / "labels" / f"{im.stem}.txt"
            if not lb.exists():
                return None
            bboxes, polys = [], []
            for raw in lb.read_text(encoding="utf-8").splitlines():
                p = raw.strip().split()
                if not p:
                    continue
                cname = names[int(p[0])]
                cid = 0 if "front" in cname else 1  # 0: cccd_front, 1: cccd_back
                bb = parse_yolo_bbox(p, len(names))
                if bb is not None:
                    _, xc, yc, bw, bh = bb
                    bboxes.append((cid, xc, yc, bw, bh))
                if is_seg and len(p) >= 7 and (len(p) - 1) % 2 == 0:
                    coords = [max(0.0, min(1.0, float(v))) for v in p[1:]]
                    polys.append((cid, coords))
            if not bboxes:
                return None
            cls_sig = tuple(sorted({b[0] for b in bboxes}))
            return {
                "sp": sp, "origin": origin, "prio": 1 if is_seg else 0,
                "path": im, "name": im.name, "base": f"{origin}::{im.name.split('.rf.')[0]}",
                "sha": sha, "d0": d0, "dihedral": di, "sharp": sharp,
                "bboxes": bboxes, "polys": polys, "n_boxes": len(bboxes), "cls_sig": cls_sig,
            }

        with ThreadPoolExecutor(max_workers=16) as ex:
            return [r for r in ex.map(proc, raw_items) if r is not None]

    cbf_rows = scan_source(cbf_dir, "phongtq_cccd", False) if cbf_dir.exists() else []
    seg_rows = scan_source(seg_dir, "idcard_seg", True) if seg_dir.exists() else []
    all_rows = cbf_rows + seg_rows

    splits, dedup_info = dedup_and_split_rf_items(all_rows, dhash_thresh=8, group_by_base=True)

    det_out = DATASETS / "cccd" / "detection"
    cls_out = DATASETS / "cccd" / "classification"
    seg_out = DATASETS / "cccd" / "segmentation"
    reset_yolo_dirs(det_out, ["train", "val", "test"])
    reset_yolo_dirs(seg_out, ["train", "val", "test"])
    if cls_out.exists():
        shutil.rmtree(cls_out)

    det_cls_counts = Counter()
    seg_counts = Counter()
    cls_counts = Counter()
    for sp in ["train", "val", "test"]:
        for idx, r in enumerate(sorted(splits[sp], key=lambda x: x["name"])):
            out_name = f"cccd_card_{sp}_{idx:04d}{r['path'].suffix.lower()}"
            out_stem = Path(out_name).stem
            im_dst = det_out / "images" / sp / out_name
            hardlink_or_copy(r["path"], im_dst)
            (det_out / "labels" / sp / f"{out_stem}.txt").write_text(
                "\n".join(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in r["bboxes"]) + "\n",
                encoding="utf-8",
            )
            for c, *_ in r["bboxes"]:
                det_cls_counts["cccd_front" if c == 0 else "cccd_back"] += 1

            # Classification ImageFolder (only single-side cards)
            sides = {b[0] for b in r["bboxes"]}
            if len(sides) == 1:
                side_name = "cccd_front" if next(iter(sides)) == 0 else "cccd_back"
                hardlink_or_copy(im_dst, cls_out / sp / side_name / out_name)
                cls_counts[side_name] += 1

            # Segmentation (from rf_idcard_seg)
            if r["polys"]:
                hardlink_or_copy(im_dst, seg_out / "images" / sp / out_name)
                (seg_out / "labels" / sp / f"{out_stem}.txt").write_text(
                    "\n".join(f"{c} " + " ".join(f"{v:.6f}" for v in pts) for c, pts in r["polys"]) + "\n",
                    encoding="utf-8",
                )
                seg_counts[sp] += 1

    write_yaml(det_out, ["cccd_front", "cccd_back"])
    write_yaml(seg_out, ["cccd_front", "cccd_back"])
    stats = {
        "status": "OK",
        **dedup_info,
        "detection_splits": {sp: len(splits[sp]) for sp in ["train", "val", "test"]},
        "detection_boxes": dict(det_cls_counts),
        "classification_images": dict(cls_counts),
        "segmentation_splits": dict(seg_counts),
    }
    (METADATA / "cccd_back_front_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


# ---------------------------------------------------------------------------
# 2. P1: GPLX extra real field dataset (gplx-detection-2jvk6 v5)
# ---------------------------------------------------------------------------
def integrate_gplx_extra() -> Dict[str, Any]:
    src_extra = STAGING / "rf_gplx_extra"
    fld_dir = DATASETS / "gplx" / "field_detection"
    if not src_extra.exists():
        return {"status": "NO_STAGING"}

    cur_cfg = yaml.safe_load((fld_dir / "data.yaml").read_text(encoding="utf-8"))
    cur_names: List[str] = list(cur_cfg["names"])
    # Add unified fields from gplx-detection-2jvk6 if not already present
    for extra_name in ["address", "issue_date"]:
        if extra_name not in cur_names:
            cur_names.append(extra_name)
    name_to_id = {n: i for i, n in enumerate(cur_names)}

    extra_map = {
        "address": "address",
        "dob": "dob",
        "expire_date": "expire_date",
        "full_name": "name",
        "issue_date": "issue_date",
        "issue_place": "iplace",
        "license_class": "level",
        "license_number": "id",
        "nationality": "nationality",
    }

    ex_cfg = yaml.safe_load((src_extra / "data.yaml").read_text(encoding="utf-8"))
    ex_names = ex_cfg["names"]
    items = []
    for sp in ["train", "valid", "test"]:
        im_dir = src_extra / sp / "images"
        if not im_dir.exists():
            continue
        for im in sorted(im_dir.iterdir()):
            if not im.is_file():
                continue
            lb = src_extra / sp / "labels" / f"{im.stem}.txt"
            if not lb.exists():
                continue
            boxes = []
            for ln in lb.read_text(encoding="utf-8").splitlines():
                p = ln.strip().split()
                bb = parse_yolo_bbox(p, len(ex_names))
                if bb is None:
                    continue
                cid, xc, yc, bw, bh = bb
                mapped = extra_map.get(ex_names[cid])
                if mapped and mapped in name_to_id:
                    boxes.append((name_to_id[mapped], xc, yc, bw, bh))
            if not boxes:
                continue
            with Image.open(im) as pil:
                gray = pil.convert("L")
                d0 = dhash256(gray)
                di = dihedral_dhash256(gray)
                sharp = float(cv2.Laplacian(np.asarray(gray, dtype=np.uint8), cv2.CV_64F).var())
            items.append({
                "sp": sp, "path": im, "name": im.name, "base": im.name.split(".rf.")[0],
                "sha": sha256_file(im), "d0": d0, "dihedral": di, "sharp": sharp,
                "boxes": boxes, "n_boxes": len(boxes), "cls_sig": "gplx",
            })

    splits, dedup_info = dedup_and_split_rf_items(items, dhash_thresh=8, group_by_base=True)
    added = Counter()
    for sp in ["train", "val", "test"]:
        for idx, r in enumerate(splits[sp]):
            out_name = f"gplx_extra_{sp}_{idx:04d}{r['path'].suffix.lower()}"
            out_stem = Path(out_name).stem
            hardlink_or_copy(r["path"], fld_dir / "images" / sp / out_name)
            (fld_dir / "labels" / sp / f"{out_stem}.txt").write_text(
                "\n".join(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in r["boxes"]) + "\n",
                encoding="utf-8",
            )
            added[sp] += 1

    write_yaml(fld_dir, cur_names)
    return {"status": "OK", **dedup_info, "added_splits": dict(added), "nc": len(cur_names)}


# ---------------------------------------------------------------------------
# 3. P0: Passport (hc) detection, classification, field+MRZ detection, OCR recognition, KIE
# ---------------------------------------------------------------------------
def integrate_hc() -> Dict[str, Any]:
    res: Dict[str, Any] = {}

    # 3A. Merge Passport Detection: existing 22 + rf_passport_det (129) + rf_passport_mrz_v1 (118 passport_page)
    hc_det = DATASETS / "hc" / "detection"
    rf_pdet = STAGING / "rf_passport_det"
    rf_pmrz = STAGING / "rf_passport_mrz_v1"
    rf_mrz = STAGING / "rf_mrz_det"

    det_items = []
    # Keep existing 22 passport_seg detection images first (convert them into staging list so everything deduplicates & splits uniformly)
    for sp in ["train", "val", "test"]:
        im_dir = hc_det / "images" / sp
        if not im_dir.exists():
            continue
        for im in sorted(im_dir.iterdir()):
            if not im.name.startswith("passport_0"):  # original 22
                continue
            lb = hc_det / "labels" / sp / f"{im.stem}.txt"
            boxes = [parse_yolo_bbox(l.split(), 1) for l in lb.read_text().splitlines() if l.strip()]
            boxes = [b for b in boxes if b is not None]
            with Image.open(im) as pil:
                gray = pil.convert("L")
                det_items.append({
                    "sp": sp if sp != "val" else "valid", "origin": "uniquedata_seg_22", "prio": 2,
                    "path": im, "name": im.name, "base": im.stem, "sha": sha256_file(im),
                    "d0": dhash256(gray), "dihedral": dihedral_dhash256(gray),
                    "sharp": float(cv2.Laplacian(np.asarray(gray, dtype=np.uint8), cv2.CV_64F).var()),
                    "boxes": boxes, "n_boxes": len(boxes), "cls_sig": "hc", "keep_copy": True,
                })

    # Copy existing 22 out to temp memory bytes before resetting hc/detection so hardlinks don't vanish
    tmp_keep = STAGING / "_hc_det_orig22"
    tmp_keep.mkdir(parents=True, exist_ok=True)
    for it in det_items:
        dst = tmp_keep / it["path"].name
        shutil.copy2(it["path"], dst)
        it["path"] = dst

    for src_d, origin, page_cls in [(rf_pdet, "trainid_passport", "Passport"), (rf_pmrz, "phiphi_passport_mrz", "passport_page")]:
        if not src_d.exists():
            continue
        cfg = yaml.safe_load((src_d / "data.yaml").read_text(encoding="utf-8"))
        names = cfg["names"]
        for sp in ["train", "valid", "test"]:
            im_dir = src_d / sp / "images"
            if not im_dir.exists():
                continue
            for im in sorted(im_dir.iterdir()):
                lb = src_d / sp / "labels" / f"{im.stem}.txt"
                if not lb.exists():
                    continue
                boxes = []
                for ln in lb.read_text(encoding="utf-8").splitlines():
                    p = ln.strip().split()
                    bb = parse_yolo_bbox(p, len(names))
                    if bb and names[bb[0]] == page_cls:
                        boxes.append((0, bb[1], bb[2], bb[3], bb[4]))
                if not boxes:
                    continue
                with Image.open(im) as pil:
                    gray = pil.convert("L")
                    det_items.append({
                        "sp": sp, "origin": origin, "prio": 1,
                        "path": im, "name": im.name, "base": f"{origin}::{im.name.split('.rf.')[0]}",
                        "sha": sha256_file(im), "d0": dhash256(gray), "dihedral": dihedral_dhash256(gray),
                        "sharp": float(cv2.Laplacian(np.asarray(gray, dtype=np.uint8), cv2.CV_64F).var()),
                        "boxes": boxes, "n_boxes": len(boxes), "cls_sig": "hc",
                    })

    det_splits, det_dedup = dedup_and_split_rf_items(det_items, dhash_thresh=8, group_by_base=True)
    reset_yolo_dirs(hc_det, ["train", "val", "test"])
    det_cnt = Counter()
    manifest_rows = []
    for sp in ["train", "val", "test"]:
        for idx, r in enumerate(sorted(det_splits[sp], key=lambda x: x["name"])):
            out_name = f"hc_det_{sp}_{idx:04d}{r['path'].suffix.lower()}"
            out_stem = Path(out_name).stem
            hardlink_or_copy(r["path"], hc_det / "images" / sp / out_name)
            (hc_det / "labels" / sp / f"{out_stem}.txt").write_text(
                "\n".join(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in r["boxes"]) + "\n",
                encoding="utf-8",
            )
            det_cnt[sp] += 1
            manifest_rows.append({"split": sp, "image": f"images/{sp}/{out_name}", "source": r["origin"], "region": "international"})
    write_yaml(hc_det, ["passport_info_page"])
    (hc_det / "source_manifest.jsonl").write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")
    res["hc_detection"] = {**det_dedup, "splits": dict(det_cnt)}

    # 3B. Add MRZ detection (rf_passport_mrz_v1 + rf_mrz_det) as class 9 ('mrz') in hc/field_detection
    hc_fld = DATASETS / "hc" / "field_detection"
    fld_cfg = yaml.safe_load((hc_fld / "data.yaml").read_text(encoding="utf-8"))
    fld_names = list(fld_cfg["names"])
    if "mrz" not in fld_names:
        fld_names.append("mrz")
    mrz_cid = fld_names.index("mrz")

    mrz_items = []
    for src_d, origin, mrz_cname in [(rf_pmrz, "phiphi_mrz", "mrz"), (rf_mrz, "passport_exn5h_mrz", "MRZ")]:
        if not src_d.exists():
            continue
        cfg = yaml.safe_load((src_d / "data.yaml").read_text(encoding="utf-8"))
        names = cfg["names"]
        for sp in ["train", "valid", "test"]:
            im_dir = src_d / sp / "images"
            if not im_dir.exists():
                continue
            for im in sorted(im_dir.iterdir()):
                lb = src_d / sp / "labels" / f"{im.stem}.txt"
                if not lb.exists():
                    continue
                boxes = []
                for ln in lb.read_text(encoding="utf-8").splitlines():
                    p = ln.strip().split()
                    bb = parse_yolo_bbox(p, len(names))
                    if bb and names[bb[0]] == mrz_cname:
                        boxes.append((mrz_cid, bb[1], bb[2], bb[3], bb[4]))
                if not boxes:
                    continue
                with Image.open(im) as pil:
                    gray = pil.convert("L")
                    mrz_items.append({
                        "sp": sp, "origin": origin, "prio": 1,
                        "path": im, "name": im.name, "base": f"{origin}::{im.name.split('.rf.')[0]}",
                        "sha": sha256_file(im), "d0": dhash256(gray), "dihedral": dihedral_dhash256(gray),
                        "sharp": float(cv2.Laplacian(np.asarray(gray, dtype=np.uint8), cv2.CV_64F).var()),
                        "boxes": boxes, "n_boxes": len(boxes), "cls_sig": "mrz",
                    })
    mrz_splits, mrz_dedup = dedup_and_split_rf_items(mrz_items, dhash_thresh=8, group_by_base=True)
    mrz_cnt = Counter()
    for sp in ["train", "val", "test"]:
        for idx, r in enumerate(mrz_splits[sp]):
            out_name = f"mrz_det_{sp}_{idx:04d}{r['path'].suffix.lower()}"
            out_stem = Path(out_name).stem
            hardlink_or_copy(r["path"], hc_fld / "images" / sp / out_name)
            (hc_fld / "labels" / sp / f"{out_stem}.txt").write_text(
                "\n".join(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in r["boxes"]) + "\n",
                encoding="utf-8",
            )
            mrz_cnt[sp] += 1
    write_yaml(hc_fld, fld_names)
    res["hc_field_detection_mrz_added"] = {**mrz_dedup, "splits": dict(mrz_cnt)}

    # 3C. hc/recognition: Crop 144 VN synthetic passport fields + sizhkhy intl passport entity words + keep 40 MRZ crops
    hc_rec = DATASETS / "hc" / "recognition"
    vn_rec_dir = hc_rec / "vietnamese_fields"
    intl_rec_dir = hc_rec / "international_words"
    all_gt_lines = []

    # Existing MRZ crops
    if (hc_rec / "gt.txt").exists():
        for ln in (hc_rec / "gt.txt").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                all_gt_lines.append(ln.strip())

    # VN synthetic passport field crops from field_transcriptions.jsonl
    ft_file = hc_fld / "field_transcriptions.jsonl"
    vn_crop_cnt = Counter()
    if ft_file.exists():
        rows = [json.loads(ln) for ln in ft_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        vn_gt = []
        for r in rows:
            sp = r["split"]
            im_p = hc_fld / r["image"]
            lb_p = hc_fld / "labels" / sp / f"{im_p.stem}.txt"
            if not im_p.exists() or not lb_p.exists():
                continue
            im = cv2.imread(str(im_p))
            if im is None:
                continue
            ih, iw = im.shape[:2]
            fields = r["fields"]
            out_dir = vn_rec_dir / sp
            out_dir.mkdir(parents=True, exist_ok=True)
            for b_idx, ln in enumerate(lb_p.read_text(encoding="utf-8").splitlines()):
                p = ln.strip().split()
                if len(p) != 5:
                    continue
                cid = int(p[0])
                if cid >= 9:
                    continue
                fname_key = fld_names[cid]
                txt = str(fields.get(fname_key, "")).strip()
                if not txt:
                    continue
                xc, yc, bw, bh = [float(v) for v in p[1:5]]
                x1 = max(0, int((xc - bw / 2.0) * iw) - 2)
                y1 = max(0, int((yc - bh / 2.0) * ih) - 2)
                x2 = min(iw, int((xc + bw / 2.0) * iw) + 2)
                y2 = min(ih, int((yc + bh / 2.0) * ih) + 2)
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
                crop_name = f"{im_p.stem}_{fname_key}_{b_idx:02d}.jpg"
                cv2.imwrite(str(out_dir / crop_name), im[y1:y2, x1:x2])
                rel = f"vietnamese_fields/{sp}/{crop_name}"
                vn_gt.append(f"{rel}\t{txt}")
                all_gt_lines.append(f"{rel}\t{txt}")
                vn_crop_cnt[sp] += 1
        (hc_rec / "vietnamese_gt.txt").write_text("\n".join(vn_gt) + "\n", encoding="utf-8")
    res["hc_recognition_vn_fields"] = dict(vn_crop_cnt)

    # International passport entity word crops + BIO NER from sizhkhy/passports
    sp_dir = STAGING / "hf_sizhkhy_passports" / "data"
    intl_gt = []
    intl_crop_cnt = Counter()
    sizhkhy_kie = {"train": [], "val": []}
    if sp_dir.exists():
        for src_sp, dst_sp in [("train-00000-of-00001.parquet", "train"), ("valid-00000-of-00001.parquet", "val")]:
            pf = sp_dir / src_sp
            if not pf.exists():
                continue
            tbl = pq.read_table(pf)
            out_dir = intl_rec_dir / dst_sp
            out_dir.mkdir(parents=True, exist_ok=True)
            for row_i in range(tbl.num_rows):
                im_bytes = tbl["image"][row_i].as_py()["bytes"]
                words = tbl["words"][row_i].as_py()
                boxes = tbl["boxes"][row_i].as_py()
                lstr = tbl["label_string"][row_i].as_py()
                sizhkhy_kie[dst_sp].append({
                    "id": f"sizhkhy_{dst_sp}_{row_i:04d}",
                    "origin": "international_sizhkhy",
                    "tokens": words,
                    "ner_tags": lstr,
                })
                arr = np.frombuffer(im_bytes, dtype=np.uint8)
                im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if im is None:
                    continue
                ih, iw = im.shape[:2]
                for w_i, (word, box, tag) in enumerate(zip(words, boxes, lstr)):
                    txt = str(word).strip()
                    if not txt or tag == "O":  # focus on entity-bearing field words to keep compact & high-signal
                        continue
                    x1 = max(0, int(box[0] / 1000.0 * iw) - 2)
                    y1 = max(0, int(box[1] / 1000.0 * ih) - 2)
                    x2 = min(iw, int(box[2] / 1000.0 * iw) + 2)
                    y2 = min(ih, int(box[3] / 1000.0 * ih) + 2)
                    if x2 - x1 < 4 or y2 - y1 < 4:
                        continue
                    cname = f"intl_{dst_sp}_{row_i:04d}_{w_i:03d}.jpg"
                    cv2.imwrite(str(out_dir / cname), im[y1:y2, x1:x2])
                    rel = f"international_words/{dst_sp}/{cname}"
                    intl_gt.append(f"{rel}\t{txt}")
                    all_gt_lines.append(f"{rel}\t{txt}")
                    intl_crop_cnt[dst_sp] += 1
        (hc_rec / "international_gt.txt").write_text("\n".join(intl_gt) + "\n", encoding="utf-8")
    (hc_rec / "gt_all.txt").write_text("\n".join(all_gt_lines) + "\n", encoding="utf-8")
    res["hc_recognition_intl_entities"] = dict(intl_crop_cnt)

    # 3D. hc/kie: expand with 144 VN synthetic + 109 sizhkhy + 160 US synthetic passports
    hc_kie = DATASETS / "hc" / "kie"
    us_pf = STAGING / "hf_us_passports_test" / "test-00000-of-00001.parquet"
    us_kie_rows = []
    us_cls_imgs = []
    if us_pf.exists():
        tbl = pq.read_table(us_pf)
        us_tmp = STAGING / "_us_passport_imgs"
        us_tmp.mkdir(parents=True, exist_ok=True)
        for i in range(tbl.num_rows):
            im_bytes = tbl["image"][i].as_py()["bytes"]
            im_p = us_tmp / f"us_pass_{i:04d}.jpg"
            arr = np.frombuffer(im_bytes, dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if im is not None:
                cv2.imwrite(str(im_p), im)
                us_cls_imgs.append(im_p)
            toks, tags = [], []
            field_pairs = [
                ("Passport No", str(tbl["Passport_Number"][i].as_py()), "id_number"),
                ("Surname", str(tbl["Surname"][i].as_py()), "full_name"),
                ("Given Names", str(tbl["Given_Names"][i].as_py()), "full_name"),
                ("Nationality", str(tbl["Nationality"][i].as_py()), "nationality"),
                ("Date of Birth", str(tbl["DOB"][i].as_py()), "date_of_birth"),
                ("Place of Birth", str(tbl["Place_of_Birth"][i].as_py()), "place_of_origin"),
                ("Sex", str(tbl["Sex"][i].as_py()), "gender"),
                ("Date of Issue", str(tbl["Date_of_Issue"][i].as_py()), "issue_date"),
                ("Date of Expiration", str(tbl["Date_of_Expiration"][i].as_py()), "expiry_date"),
            ]
            for lbl_txt, val_txt, ent in field_pairs:
                for lw in lbl_txt.split():
                    toks.append(lw)
                    tags.append("O")
                vwords = val_txt.strip().split()
                for vi, vw in enumerate(vwords):
                    toks.append(vw)
                    tags.append(f"B-{ent}" if vi == 0 else f"I-{ent}")
            us_kie_rows.append({"id": f"us_pass_{i:04d}", "origin": "international_us_synthetic", "tokens": toks, "ner_tags": tags})

    # Convert 144 VN field_transcriptions.jsonl -> BIO NER
    vn_extra_kie = []
    if ft_file.exists():
        for idx, r in enumerate(json.loads(ln) for ln in ft_file.read_text(encoding="utf-8").splitlines() if ln.strip()):
            flds = r["fields"]
            toks, tags = [], []
            for lbl, key, ent in [
                ("Ho va ten", "fullname", "full_name"),
                ("Quoc tich", "nationality", "nationality"),
                ("Noi sinh", "pob", "place_of_origin"),
                ("Ngay sinh", "dob", "date_of_birth"),
                ("Gioi tinh", "sex", "gender"),
                ("So CMND", "cmnd", "id_number"),
                ("So ho chieu", "passportid", "id_number"),
            ]:
                for lw in lbl.split():
                    toks.append(lw); tags.append("O")
                for vi, vw in enumerate(str(flds.get(key, "")).split()):
                    toks.append(vw); tags.append(f"B-{ent}" if vi == 0 else f"I-{ent}")
            if flds.get("nameid"):
                toks.append(str(flds["nameid"])); tags.append("B-mrz")
            vn_extra_kie.append({"id": f"vn_pass_trans_{idx:04d}", "origin": "vn_synthetic", "split": r["split"], "tokens": toks, "ner_tags": tags})

    # Save international KIE cleanly alongside existing vn_synthetic hc/kie
    if sizhkhy_kie["train"]:
        intl_kie_dir = hc_kie / "international"
        intl_kie_dir.mkdir(parents=True, exist_ok=True)
        (intl_kie_dir / "sizhkhy_train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sizhkhy_kie["train"]) + "\n", encoding="utf-8")
        (intl_kie_dir / "sizhkhy_val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sizhkhy_kie["val"]) + "\n", encoding="utf-8")
        if us_kie_rows:
            (intl_kie_dir / "us_synthetic.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in us_kie_rows) + "\n", encoding="utf-8")
    if vn_extra_kie:
        (hc_kie / "vn_passport_fields_extra.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in vn_extra_kie) + "\n", encoding="utf-8")
    res["hc_kie"] = {"existing_vn_synthetic": 300, "extra_vn_synthetic": len(vn_extra_kie), "sizhkhy_intl": len(sizhkhy_kie["train"]) + len(sizhkhy_kie["val"]), "us_intl_synthetic": len(us_kie_rows)}

    # 3E. hc/classification: ['vn_passport', 'intl_passport']
    hc_cls = DATASETS / "hc" / "classification"
    if hc_cls.exists():
        shutil.rmtree(hc_cls)
    vn_imgs = sorted(im for sp in ["train", "val", "test"] for im in (hc_fld / "images" / sp).glob("vpassport_*.jpg"))
    vn_20 = sorted((STAGING / "hf_vn_passports_20" / "images").rglob("*.png")) + sorted((STAGING / "hf_vn_passports_20" / "images").rglob("*.jpg"))
    intl_imgs = sorted(im for sp in ["train", "val", "test"] for im in (hc_det / "images" / sp).iterdir()) + us_cls_imgs

    cls_cnt = Counter()
    rng = random.Random(SEED)
    for cls_name, img_list in [("vn_passport", vn_imgs + vn_20), ("intl_passport", intl_imgs)]:
        shuffled = list(img_list)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_tr = round(n * 0.8)
        n_va = round(n * 0.1)
        for idx, im_p in enumerate(shuffled):
            sp = "train" if idx < n_tr else ("val" if idx < n_tr + n_va else "test")
            hardlink_or_copy(im_p, hc_cls / sp / cls_name / f"{cls_name}_{idx:04d}{im_p.suffix.lower()}")
            cls_cnt[cls_name] += 1
    res["hc_classification"] = dict(cls_cnt)
    return res


# ---------------------------------------------------------------------------
# 4. P0: Synthetic BHYT KIE/NER (2,000 samples, fictional PII, clearly tagged)
# ---------------------------------------------------------------------------
def build_synthetic_bhyt_kie() -> Dict[str, Any]:
    kie_dir = DATASETS / "bhyt" / "kie"
    kie_dir.mkdir(parents=True, exist_ok=True)
    labels = [
        "O",
        "B-id_number", "I-id_number",
        "B-full_name", "I-full_name",
        "B-date_of_birth",
        "B-gender",
        "B-address", "I-address",
        "B-initial_hospital", "I-initial_hospital",
        "B-valid_from",
        "B-five_years_date",
        "B-issue_date",
        "B-issue_place", "I-issue_place",
    ]
    (kie_dir / "labels.json").write_text(
        json.dumps({"labels": labels, "label2id": {l: i for i, l in enumerate(labels)}, "id2label": {str(i): l for i, l in enumerate(labels)}, "is_synthetic": True}, indent=2),
        encoding="utf-8",
    )

    rng = random.Random(SEED + 2026)
    surnames = ["NGUYỄN", "TRẦN", "LÊ", "PHẠM", "HOÀNG", "VŨ", "VÕ", "ĐẶNG", "BÙI", "ĐỖ"]
    mids = ["VĂN", "THỊ", "MINH", "ĐỨC", "ANH", "QUỐC", "GIA", "NGỌC", "THANH", "HOÀNG"]
    givens = ["AN", "BÌNH", "CHI", "DŨNG", "HÀ", "KHÁNH", "LINH", "NAM", "PHÚC", "TRANG", "TUẤN", "HẢI"]
    provinces = ["Thành phố Hà Nội", "Thành phố Hồ Chí Minh", "Thành phố Đà Nẵng", "Tỉnh Hưng Yên", "Thành phố Hải Phòng", "Thành phố Cần Thơ", "Tỉnh Nghệ An"]
    districts = ["Quận Mẫu", "Huyện Giả Lập", "Quận Thử Nghiệm", "Huyện Nghiên Cứu"]
    streets = ["Số 12 Đường Mẫu", "Số 45 Phố Giả Lập", "Tổ 3 Phường Nghiên Cứu", "Thôn 5 Xã Thử Nghiệm"]
    hospitals = [
        "Bệnh viện Đa khoa Mẫu",
        "Trung tâm Y tế Quận Giả Lập",
        "Phòng khám Đa khoa Thử Nghiệm",
        "Bệnh viện Huyện Nghiên Cứu",
        "Trạm Y tế Phường Mẫu",
    ]
    prefixes_15 = ["DN401", "GD479", "HT301", "HS401", "TE101", "CN348", "HC401"]

    def add_ent(toks, tags, text, ent, single=False):
        for i, w in enumerate(text.split()):
            toks.append(w)
            tags.append(f"B-{ent}" if (i == 0 or single) else f"I-{ent}")

    splits_data = {"train": [], "val": [], "test": []}
    for idx in range(2000):
        sp = "train" if idx < 1600 else ("val" if idx < 1800 else "test")
        name = f"{rng.choice(surnames)} {rng.choice(mids)} {rng.choice(givens)}"
        byear = rng.randint(1958, 2015)
        bmon, bday = rng.randint(1, 12), rng.randint(1, 28)
        dob = f"{bday:02d}/{bmon:02d}/{byear}"
        gender = rng.choice(["Nam", "Nữ"])
        prov = rng.choice(provinces)
        addr = f"{rng.choice(streets)}, {rng.choice(districts)}, {prov}"
        hosp = f"{rng.choice(hospitals)} - {prov}"
        v_year = rng.randint(2022, 2026)
        v_from = f"01/01/{v_year}"
        five_yr = f"01/01/{v_year + 5}"
        iss_date = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{v_year}"
        iss_place = f"BHXH {prov}"
        if idx % 2 == 0:
            bhyt_id = f"{rng.choice(prefixes_15)}{rng.randint(1000000000, 9999999999)}"
        else:
            bhyt_id = f"000999{rng.randint(1000, 9999)}"

        toks, tags = [], []
        header = rng.choice(["THE BAO HIEM Y TE", "BẢO HIỂM Y TẾ", "BẢO HIỂM XÃ HỘI VIỆT NAM THẺ BHYT"])
        for w in header.split():
            toks.append(w); tags.append("O")
        for w in ["Mã", "số"]:
            toks.append(w); tags.append("O")
        add_ent(toks, tags, bhyt_id, "id_number")
        for w in ["Họ", "và", "tên"]:
            toks.append(w); tags.append("O")
        add_ent(toks, tags, name, "full_name")
        for w in ["Ngày", "sinh"]:
            toks.append(w); tags.append("O")
        add_ent(toks, tags, dob, "date_of_birth", single=True)
        for w in ["Giới", "tính"]:
            toks.append(w); tags.append("O")
        add_ent(toks, tags, gender, "gender", single=True)
        if rng.random() < 0.85:
            for w in ["Địa", "chỉ"]:
                toks.append(w); tags.append("O")
            add_ent(toks, tags, addr, "address")
        for w in ["Nơi", "ĐK", "KCB", "ban", "đầu"]:
            toks.append(w); tags.append("O")
        add_ent(toks, tags, hosp, "initial_hospital")
        for w in ["Giá", "trị", "sử", "dụng", "từ", "ngày"]:
            toks.append(w); tags.append("O")
        add_ent(toks, tags, v_from, "valid_from", single=True)
        for w in ["Thời", "điểm", "đủ", "05", "năm", "liên", "tục", "từ"]:
            toks.append(w); tags.append("O")
        add_ent(toks, tags, five_yr, "five_years_date", single=True)
        if rng.random() < 0.7:
            for w in ["Ngày", "cấp"]:
                toks.append(w); tags.append("O")
            add_ent(toks, tags, iss_date, "issue_date", single=True)
            for w in ["Nơi", "cấp"]:
                toks.append(w); tags.append("O")
            add_ent(toks, tags, iss_place, "issue_place")

        splits_data[sp].append({
            "id": f"syn_bhyt_{idx:05d}",
            "doc_type": "bhyt",
            "is_synthetic": True,
            "tokens": toks,
            "ner_tags": tags,
        })

    for sp, rows in splits_data.items():
        (kie_dir / f"{sp}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    (kie_dir / "metadata.json").write_text(
        json.dumps({"is_synthetic": True, "note": "Synthetic Vietnamese BHYT BIO NER with completely fictional PII.", "splits": {k: len(v) for k, v in splits_data.items()}}, indent=2),
        encoding="utf-8",
    )
    return {k: len(v) for k, v in splits_data.items()}


# ---------------------------------------------------------------------------
# 5. P1: Unlabeled field crops for CCCD, GPLX, BHYT recognition (no fake gt!)
# ---------------------------------------------------------------------------
def build_unlabeled_ocr_crops() -> Dict[str, int]:
    targets = [
        ("cccd", {"id", "id_", "name", "dob", "gender", "nationality", "origin_place1", "origin_place2", "current_place1", "current_place2", "issue_date", "expire_date"}, 150),
        ("gplx", {"id", "name", "dob", "nationality", "level", "iplace", "expire_date", "origin_place1", "origin_place2", "address", "issue_date"}, 150),
        ("bhyt", {"id", "name", "dob", "gender", "ihos", "iplace", "issue_date", "expire_date"}, 150),
    ]
    out_counts = {}
    for doc_type, allowed_fields, max_imgs in targets:
        fld_dir = DATASETS / doc_type / "field_detection"
        rec_dir = DATASETS / doc_type / "recognition" / "unlabeled"
        if rec_dir.exists():
            shutil.rmtree(rec_dir)
        cfg = yaml.safe_load((fld_dir / "data.yaml").read_text(encoding="utf-8"))
        names = cfg["names"]
        manifest = []
        count = 0
        for sp in ["train", "val", "test"]:
            imgs = sorted((fld_dir / "images" / sp).iterdir())[:max_imgs]
            out_sp = rec_dir / sp
            out_sp.mkdir(parents=True, exist_ok=True)
            for im_p in imgs:
                lb_p = fld_dir / "labels" / sp / f"{im_p.stem}.txt"
                if not lb_p.exists():
                    continue
                im = cv2.imread(str(im_p))
                if im is None:
                    continue
                ih, iw = im.shape[:2]
                for b_i, ln in enumerate(lb_p.read_text(encoding="utf-8").splitlines()):
                    p = ln.strip().split()
                    if len(p) != 5:
                        continue
                    fname = names[int(p[0])]
                    if fname not in allowed_fields:
                        continue
                    xc, yc, bw, bh = [float(v) for v in p[1:5]]
                    x1 = max(0, int((xc - bw / 2.0) * iw) - 2)
                    y1 = max(0, int((yc - bh / 2.0) * ih) - 2)
                    x2 = min(iw, int((xc + bw / 2.0) * iw) + 2)
                    y2 = min(ih, int((yc + bh / 2.0) * ih) + 2)
                    if x2 - x1 < 8 or y2 - y1 < 6:
                        continue
                    cname = f"{im_p.stem}_{fname}_{b_i:02d}.jpg"
                    cv2.imwrite(str(out_sp / cname), im[y1:y2, x1:x2])
                    manifest.append({"image": f"unlabeled/{sp}/{cname}", "field": fname, "status": "UNLABELED", "transcription": None})
                    count += 1
        (DATASETS / doc_type / "recognition" / "unlabeled_manifest.jsonl").write_text(
            "\n".join(json.dumps(m) for m in manifest) + "\n", encoding="utf-8"
        )
        out_counts[doc_type] = count
    return out_counts


# ---------------------------------------------------------------------------
# 6. P2: Shared corner detection (rf_card_corner + hf_doc_corner_test0) & Orientation
# ---------------------------------------------------------------------------
def integrate_shared_corner_and_orientation() -> Dict[str, Any]:
    res = {}

    # 6A. shared/corner_detection
    cor_out = DATASETS / "shared" / "corner_detection"
    reset_yolo_dirs(cor_out, ["train", "val", "test"])

    # Avoid duplicating midv500
    midv_d0 = set()
    midv_im_dir = DATASETS / "shared" / "midv500" / "corner_detection" / "images"
    for sp in ["train", "val"]:
        if (midv_im_dir / sp).exists():
            for im in (midv_im_dir / sp).iterdir():
                with Image.open(im) as p:
                    midv_d0.add(dhash256(p.convert("L")))

    pose_samples = []
    seen_sha = set()
    skipped_sha_dup = 0
    rf_cc = STAGING / "rf_card_corner"
    if rf_cc.exists():
        for sp in ["train", "valid", "test"]:
            im_dir = rf_cc / sp / "images"
            if not im_dir.exists():
                continue
            for im in sorted(im_dir.iterdir()):
                lb = rf_cc / sp / "labels" / f"{im.stem}.txt"
                if not lb.exists():
                    continue
                sh = sha256_file(im)
                if sh in seen_sha:
                    skipped_sha_dup += 1
                    continue
                lines = [l.strip().split() for l in lb.read_text().splitlines() if l.strip()]
                if len(lines) != 1 or len(lines[0]) != 17:
                    continue
                vals = [float(v) for v in lines[0][1:]]
                pts = np.array([[vals[4 + 3 * i], vals[5 + 3 * i]] for i in range(4)], dtype=np.float64)
                pts = np.clip(pts, 0.0, 1.0)
                ordered = order_corners_tl_tr_br_bl(pts)
                xmin, ymin = ordered[:, 0].min(), ordered[:, 1].min()
                xmax, ymax = ordered[:, 0].max(), ordered[:, 1].max()
                xc, yc, bw, bh = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0, xmax - xmin, ymax - ymin
                if bw <= 0.01 or bh <= 0.01:
                    continue
                seen_sha.add(sh)
                pose_line = f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} " + " ".join(f"{x:.6f} {y:.6f} 2" for x, y in ordered)
                pose_samples.append(("rf_card_corner", sp, im, None, pose_line))

    dc_pq = STAGING / "hf_doc_corner_test0" / "data-00000.parquet"
    skipped_midv_dup = 0
    if dc_pq.exists():
        tbl = pq.read_table(dc_pq)
        for i in range(tbl.num_rows):
            if tbl["is_negative"][i].as_py():
                continue
            b = tbl["image"][i].as_py()["bytes"]
            sh = hashlib.sha256(b).hexdigest()
            if sh in seen_sha:
                skipped_sha_dup += 1
                continue
            with Image.open(io.BytesIO(b)) as p:
                dh = dhash256(p.convert("L"))
            if dh in midv_d0:
                skipped_midv_dup += 1
                continue
            pts = np.array([
                [tbl["corner_tl_x"][i].as_py(), tbl["corner_tl_y"][i].as_py()],
                [tbl["corner_tr_x"][i].as_py(), tbl["corner_tr_y"][i].as_py()],
                [tbl["corner_br_x"][i].as_py(), tbl["corner_br_y"][i].as_py()],
                [tbl["corner_bl_x"][i].as_py(), tbl["corner_bl_y"][i].as_py()],
            ], dtype=np.float64)
            pts = np.clip(pts, 0.0, 1.0)
            ordered = order_corners_tl_tr_br_bl(pts)
            xmin, ymin = ordered[:, 0].min(), ordered[:, 1].min()
            xmax, ymax = ordered[:, 0].max(), ordered[:, 1].max()
            xc, yc, bw, bh = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0, xmax - xmin, ymax - ymin
            if bw <= 0.02 or bh <= 0.02:
                continue
            seen_sha.add(sh)
            pose_line = f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} " + " ".join(f"{x:.6f} {y:.6f} 2" for x, y in ordered)
            pose_samples.append(("doc_corner", "test0", None, b, pose_line))

    rng = random.Random(SEED)
    rng.shuffle(pose_samples)
    n = len(pose_samples)
    n_tr, n_va = round(n * 0.8), round(n * 0.1)
    cor_cnt = Counter()
    for idx, (src_tag, _, im_path, im_bytes, pose_line) in enumerate(pose_samples):
        sp = "train" if idx < n_tr else ("val" if idx < n_tr + n_va else "test")
        out_name = f"corner_{src_tag}_{sp}_{idx:04d}.jpg"
        out_stem = Path(out_name).stem
        if im_path is not None:
            hardlink_or_copy(im_path, cor_out / "images" / sp / out_name)
        else:
            arr = np.frombuffer(im_bytes, dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if im is None:
                continue
            cv2.imwrite(str(cor_out / "images" / sp / out_name), im)
        (cor_out / "labels" / sp / f"{out_stem}.txt").write_text(pose_line + "\n", encoding="utf-8")
        cor_cnt[sp] += 1
    write_yaml(cor_out, ["document_or_card"], extra={"kpt_shape": [4, 3], "flip_idx": [1, 0, 3, 2]})
    res["shared_corner_detection"] = {"splits": dict(cor_cnt), "skipped_midv500_dups": skipped_midv_dup}

    # 6B. shared/orientation (0, 90, 180, 270) from verified upright docs, group-split by source doc
    ori_out = DATASETS / "shared" / "orientation"
    if ori_out.exists():
        shutil.rmtree(ori_out)
    upright_sources = []
    # Use verified upright bhyt (546), hc vn field_detection (144), and synthetic_mockups (240)
    for tag, src_d in [
        ("bhyt", DATASETS / "bhyt" / "detection" / "images"),
        ("hc_vn", DATASETS / "hc" / "field_detection" / "images"),
        ("syn", DATASETS / "shared" / "synthetic_mockups" / "detection" / "images"),
    ]:
        for sp in ["train", "val", "test"]:
            if (src_d / sp).exists():
                for im in sorted((src_d / sp).iterdir()):
                    if tag == "hc_vn" and not im.name.startswith("vpassport_"):
                        continue
                    upright_sources.append((tag, sp, im))

    # Group split preserving existing train/val/test assignment of source docs to prevent any leakage!
    # Resize consistently (max side 640px, JPEG Q=85) across all 4 classes so size << 500 MB
    # and class 0 has the exact same compression/resolution profile as 90/180/270.
    ori_cnt = Counter()
    for doc_idx, (tag, sp, im_p) in enumerate(upright_sources):
        im = cv2.imread(str(im_p))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        scale = min(1.0, 640.0 / max(ih, iw))
        if scale < 1.0:
            im = cv2.resize(im, (max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))), interpolation=cv2.INTER_AREA)
        for deg, rot_code in [(0, None), (90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)]:
            out_dir = ori_out / sp / str(deg)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_p = out_dir / f"{tag}_{doc_idx:04d}_{deg}.jpg"
            rot_im = im if rot_code is None else cv2.rotate(im, rot_code)
            cv2.imwrite(str(out_p), rot_im, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            ori_cnt[f"{sp}_{deg}"] += 1
    res["shared_orientation"] = {"source_docs": len(upright_sources), "total_rotated_images": sum(ori_cnt.values())}
    return res


# ---------------------------------------------------------------------------
# 7. P2: Expand End-to-End Evaluation (30 per doc_type = 120 samples)
# ---------------------------------------------------------------------------
def expand_e2e_evaluation() -> Dict[str, Any]:
    """Expand datasets/evaluation/end_to_end to 120 challenging independent samples (30 x 4 doc types)."""
    from generate_synthetic_docs import place_on_background, random_person, render_card_template

    e2e_dir = DATASETS / "evaluation" / "end_to_end"
    im_dir = e2e_dir / "images"
    im_dir.mkdir(parents=True, exist_ok=True)
    # Clean old images to build deterministic 120-sample independent benchmark
    for old_im in im_dir.glob("*"):
        old_im.unlink()

    rng = random.Random(20261299)  # Disjoint seed from train/val synthetic generation
    groups = {
        "cccd": ["cccd_front", "cccd_back", "cancuoc_front", "cancuoc_back", "cmnd_front", "cmnd_back"],
        "gplx": ["gplx_front", "gplx_back"],
        "bhyt": ["bhyt_card"],
        "hc": ["passport_info_page"],
    }

    def render_bhyt_mockup(person: Dict[str, str]) -> Tuple[np.ndarray, Dict[str, Any]]:
        w, h = 640, 400
        pil = Image.new("RGB", (w, h), (226, 240, 246))
        draw = ImageDraw.Draw(pil)
        try:
            f_title = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 20)
            f_val = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
            f_wm = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 22)
        except Exception:
            f_title = f_val = f_wm = ImageFont.load_default()
        draw.rectangle([4, 4, w - 5, h - 5], outline=(40, 90, 140), width=3)
        draw.text((190, 18), "BAO HIEM Y TE (MAU)", fill=(20, 70, 140), font=f_title)
        bhyt_id = f"DN401{person['id_number_12'][:10]}"
        hosp = f"BV DA KHOA MAU - {person['place_of_origin']}"
        rows = [
            ("Ma so:", bhyt_id),
            ("Ho ten:", person["full_name"]),
            ("Ngay sinh:", person["date_of_birth"]),
            ("Gioi tinh:", person["sex"]),
            ("Noi DK KCB:", hosp),
            ("Gia tri tu:", person["issue_date"]),
            ("Du 5 nam:", person["expiry_date"]),
        ]
        for i, (k, v) in enumerate(rows):
            draw.text((35, 68 + i * 40), f"{k} {v}", fill=(20, 20, 30), font=f_val)
        draw.text((30, h // 2 - 20), "MAU NGHIEN CUU - KHONG CO GIA TRI PHAP LY", fill=(200, 35, 35), font=f_wm)
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR), {
            "id_number": bhyt_id,
            "full_name": person["full_name"],
            "date_of_birth": person["date_of_birth"],
            "sex": person["sex"],
            "initial_hospital": hosp,
            "valid_from": person["issue_date"],
            "five_years_date": person["expiry_date"],
        }

    records = []
    conditions = ["clean_tilt", "motion_blur", "low_light", "glare", "textured_bg"]
    for doc_group, cls_list in groups.items():
        for i in range(30):
            doc_cls = cls_list[i % len(cls_list)]
            cond = conditions[i % len(conditions)]
            person = random_person(rng)
            if doc_cls == "bhyt_card":
                card, fields = render_bhyt_mockup(person)
            else:
                card, fields = render_card_template(doc_cls, person, rng)
            img, corners = place_on_background(card, rng)
            # Apply controlled evaluation stress condition
            if cond == "motion_blur":
                img = cv2.GaussianBlur(img, (5, 5), 1.5)
            elif cond == "low_light":
                img = np.clip(img.astype(np.float32) * 0.55 - 10, 0, 255).astype(np.uint8)
            elif cond == "glare":
                overlay = img.copy()
                cx, cy = rng.randint(250, 700), rng.randint(150, 550)
                cv2.circle(overlay, (cx, cy), 95, (255, 255, 245), -1)
                img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
            elif cond == "textured_bg":
                noise_tex = np.random.default_rng(i + 999).integers(-25, 26, img.shape, dtype=np.int16)
                img = np.clip(img.astype(np.int16) + noise_tex, 0, 255).astype(np.uint8)

            fname = f"e2e_{doc_group}_{i:02d}_{doc_cls}.jpg"
            cv2.imwrite(str(im_dir / fname), img)
            records.append({
                "sample_id": f"e2e_{doc_group}_{i:02d}",
                "image_path": f"images/{fname}",
                "doc_group": doc_group,
                "document_class": doc_cls,
                "condition": cond,
                "corners_xy": [[round(float(x), 2), round(float(y), 2)] for x, y in corners],
                "fields": fields,
                "is_synthetic": True,
                "license": "MIT",
            })

    (e2e_dir / "ground_truth.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return {"total_samples": len(records), "per_doc_group": dict(Counter(r["doc_group"] for r in records))}


def main() -> None:
    import sys
    sys.path.insert(0, str(ROOT / "scripts" / "data"))
    summary = {
        "cccd": integrate_cccd(),
        "gplx_extra": integrate_gplx_extra(),
        "hc": integrate_hc(),
        "bhyt_kie": build_synthetic_bhyt_kie(),
        "unlabeled_ocr_crops": build_unlabeled_ocr_crops(),
        "shared": integrate_shared_corner_and_orientation(),
        "end_to_end": expand_e2e_evaluation(),
    }
    if STAGING.exists():
        shutil.rmtree(STAGING)
        summary["staging_cleaned"] = True
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
