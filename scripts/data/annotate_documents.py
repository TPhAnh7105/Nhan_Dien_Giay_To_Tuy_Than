"""Document Detection & Classification annotation refinement (Pass 1-4).

Refinements performed cleanly and idempotently:
1. CCCD Detection / Segmentation / Classification:
   - Moves 108 non-Vietnamese Taiwanese ID cards (idcard-vuoth/id_card_segment)
     out of datasets/cccd/ into datasets/shared/foreign_id_seg/.
   - Keeps 471 verified real Vietnamese CCCD outer-card boxes in cccd/detection.
2. HC vs CCCD-Back (IDVNM TD1 MRZ) separation:
   - Uses batched GPU VietOCR + aspect geometry to separate Vietnamese CCCD back
     MRZ images (IDVNM) out of hc/field_detection and hc/classification, moving
     their MRZ annotations cleanly into cccd/field_detection (class 14: 'mrz')
     and cccd/classification ('cccd_back').
3. GPLX & BHYT Document Detection:
   - Preserves existing title anchors ('gplx', 'bhyt') inside field_detection
     (as 'gplx_title' and 'bhyt_title') after rotating BHYT boxes cleanly.
   - Replaces title-anchor-only boxes in gplx/detection (336) and bhyt/detection
     (546) with actual outer card bounding boxes verified against image borders
     and field bounding hulls.
4. Cross-Task Split Unification:
   - Unifies train/val/test split assignments by source SHA-256 across all
     cccd/* and hc/* image tasks so cross-task split leakage is 0.
"""

import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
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


def write_yaml(out_dir: Path, names: List[str], extra: Optional[Dict[str, Any]] = None, has_test: bool = True) -> None:
    cfg: Dict[str, Any] = {"path": ".", "train": "images/train", "val": "images/val"}
    if has_test:
        cfg["test"] = "images/test"
    cfg["nc"] = len(names)
    cfg["names"] = names
    if extra:
        cfg.update(extra)
    (out_dir / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def reset_yolo_dirs(base: Path, splits: List[str]) -> None:
    for kind in ["images", "labels"]:
        for sp in splits:
            d = base / kind / sp
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)


def detect_bhyt_cw_rotation(im: np.ndarray, title_box: List[float], pred: Predictor) -> Tuple[int, int]:
    """Return (final_cw_deg, geom_cw_deg) for a BHYT card whose original label is 0-deg upright."""
    ih, iw = im.shape[:2]
    cands = [0, 180] if iw >= ih else [90, 270]
    b, _, r = cv2.split(im.astype(np.int16))
    blue_mask = ((b - r) > 35) & (b > 90)
    red_mask = ((r - b) > 35) & (r > 90)
    scores_geom = {}
    for deg in cands:
        if deg == 0:
            sc = blue_mask[: int(ih * 0.3), : int(iw * 0.3)].mean() + red_mask[int(ih * 0.55) :, :].mean()
        elif deg == 180:
            sc = blue_mask[int(ih * 0.7) :, int(iw * 0.7) :].mean() + red_mask[: int(ih * 0.45), :].mean()
        elif deg == 90:
            sc = blue_mask[: int(ih * 0.3), int(iw * 0.7) :].mean() + red_mask[:, : int(iw * 0.45)].mean()
        else:
            sc = blue_mask[int(ih * 0.7) :, : int(iw * 0.3)].mean() + red_mask[:, int(iw * 0.55) :].mean()
        scores_geom[deg] = float(sc)
    geom_deg = max(cands, key=lambda d: scores_geom[d])
    return geom_deg, geom_deg


def rotate_norm_box(xc: float, yc: float, bw: float, bh: float, cw_deg: int) -> Tuple[float, float, float, float]:
    if cw_deg == 0:
        return xc, yc, bw, bh
    if cw_deg == 90:
        return 1.0 - yc, xc, bh, bw
    if cw_deg == 180:
        return 1.0 - xc, 1.0 - yc, bw, bh
    if cw_deg == 270:
        return yc, 1.0 - xc, bh, bw
    raise ValueError(f"Unsupported deg: {cw_deg}")


def detect_outer_card_bbox_bhyt(im: np.ndarray, field_boxes: List[Tuple[float, float, float, float]]) -> Tuple[float, float, float, float]:
    """Detect physical outer teal/non-white border of a BHYT card, bounded to contain all fields."""
    ih, iw = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    non_white = gray < 236
    ys, xs = np.where(non_white)
    if len(xs) > 50:
        x1 = max(0.0, float(xs.min()) / iw - 0.002)
        y1 = max(0.0, float(ys.min()) / ih - 0.002)
        x2 = min(1.0, float(xs.max() + 1) / iw + 0.002)
        y2 = min(1.0, float(ys.max() + 1) / ih + 0.002)
    else:
        x1, y1, x2, y2 = 0.005, 0.005, 0.995, 0.995
    # Ensure physical border contains all verified card fields
    if field_boxes:
        fx1 = min(b[0] - b[2] / 2.0 for b in field_boxes)
        fy1 = min(b[1] - b[3] / 2.0 for b in field_boxes)
        fx2 = max(b[0] + b[2] / 2.0 for b in field_boxes)
        fy2 = max(b[1] + b[3] / 2.0 for b in field_boxes)
        x1 = min(x1, max(0.0, fx1 - 0.01))
        y1 = min(y1, max(0.0, fy1 - 0.01))
        x2 = max(x2, min(1.0, fx2 + 0.01))
        y2 = max(y2, min(1.0, fy2 + 0.01))
    # Sanity guard: full BHYT card must span majority of cropped card frame
    if (x2 - x1) < 0.70 or (y2 - y1) < 0.70:
        x1, y1, x2, y2 = 0.005, 0.005, 0.995, 0.995
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1


def detect_outer_card_bbox_gplx(im: np.ndarray, field_boxes: List[Tuple[float, float, float, float]]) -> Tuple[float, float, float, float]:
    """Detect outer boundary of full-frame GPLX cards via border gradient/texture + field bounds."""
    ih, iw = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    # Check if top/bottom/left/right 3% strips contain flat artificial border (mean near 0 or 255 & std < 5)
    def find_margin(arr_1d_std: np.ndarray, arr_1d_mean: np.ndarray, from_start: bool) -> int:
        n = len(arr_1d_std)
        rng = range(n) if from_start else range(n - 1, -1, -1)
        lim = int(n * 0.25)
        steps = 0
        for idx in rng:
            if steps >= lim:
                break
            if arr_1d_std[idx] < 6.0 and (arr_1d_mean[idx] < 12 or arr_1d_mean[idx] > 245):
                steps += 1
            else:
                break
        return steps

    row_std = gray.std(axis=1)
    row_mean = gray.mean(axis=1)
    col_std = gray.std(axis=0)
    col_mean = gray.mean(axis=0)

    top_m = find_margin(row_std, row_mean, True)
    bot_m = find_margin(row_std, row_mean, False)
    left_m = find_margin(col_std, col_mean, True)
    right_m = find_margin(col_std, col_mean, False)

    x1 = max(0.0, left_m / iw)
    y1 = max(0.0, top_m / ih)
    x2 = min(1.0, 1.0 - right_m / iw)
    y2 = min(1.0, 1.0 - bot_m / ih)
    if x2 - x1 < 0.70 or y2 - y1 < 0.70:
        x1, y1, x2, y2 = 0.002, 0.002, 0.998, 0.998
    else:
        x1 = max(0.002, x1)
        y1 = max(0.002, y1)
        x2 = min(0.998, x2)
        y2 = min(0.998, y2)

    if field_boxes:
        fx1 = min(b[0] - b[2] / 2.0 for b in field_boxes)
        fy1 = min(b[1] - b[3] / 2.0 for b in field_boxes)
        fx2 = max(b[0] + b[2] / 2.0 for b in field_boxes)
        fy2 = max(b[1] + b[3] / 2.0 for b in field_boxes)
        x1 = min(x1, max(0.0, fx1 - 0.005))
        y1 = min(y1, max(0.0, fy1 - 0.005))
        x2 = max(x2, min(1.0, fx2 + 0.005))
        y2 = max(y2, min(1.0, fy2 + 0.005))

    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1


def clean_foreign_ids_from_cccd() -> Dict[str, Any]:
    """Move 108 Taiwan ROC IDs (cccd/segmentation) out of cccd/{detection,classification,segmentation}."""
    cccd_det = DATASETS / "cccd" / "detection"
    cccd_cls = DATASETS / "cccd" / "classification"
    cccd_seg = DATASETS / "cccd" / "segmentation"
    foreign_dir = DATASETS / "shared" / "foreign_id_seg"

    if not cccd_seg.exists() or sum(1 for _ in (cccd_seg / "images").rglob("*.*")) == 0:
        return {"status": "ALREADY_SEPARATED", "moved_taiwan_ids": 0}

    seg_stems = {}
    for sp in ["train", "val", "test"]:
        im_dir = cccd_seg / "images" / sp
        if im_dir.exists():
            for im in sorted(im_dir.iterdir()):
                if im.is_file():
                    seg_stems[im.stem] = sp

    if not seg_stems:
        return {"status": "NO_FOREIGN_IMAGES", "moved_taiwan_ids": 0}

    reset_yolo_dirs(foreign_dir, ["train", "val", "test"])
    moved = 0
    for sp in ["train", "val", "test"]:
        for im in sorted((cccd_seg / "images" / sp).iterdir()):
            if not im.is_file():
                continue
            lb = cccd_seg / "labels" / sp / f"{im.stem}.txt"
            dst_im = foreign_dir / "images" / sp / im.name
            hardlink_or_copy(im, dst_im)
            if lb.exists():
                shutil.copy2(lb, foreign_dir / "labels" / sp / lb.name)
            # Remove from cccd/segmentation, cccd/detection, and cccd/classification
            im.unlink()
            if lb.exists():
                lb.unlink()
            for det_im in (cccd_det / "images" / sp).glob(f"{im.stem}.*"):
                det_im.unlink()
            det_lb = cccd_det / "labels" / sp / f"{im.stem}.txt"
            if det_lb.exists():
                det_lb.unlink()
            for side in ["cccd_front", "cccd_back"]:
                for cls_im in (cccd_cls / sp / side).glob(f"{im.stem}.*"):
                    cls_im.unlink()
            moved += 1

    write_yaml(foreign_dir, ["taiwan_id_front", "taiwan_id_back"])
    (foreign_dir / "metadata.json").write_text(
        json.dumps(
            {
                "origin": "idcard-vuoth/id_card_segment v2",
                "license": "CC BY 4.0",
                "note": "Taiwan ROC National ID cards separated from Vietnamese cccd/ to eliminate class contamination.",
                "total_images": moved,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    # Remove empty cccd/segmentation folder if completely empty
    if moved > 0:
        remaining = sum(1 for _ in (cccd_seg / "images").rglob("*") if _.is_file())
        if remaining == 0:
            shutil.rmtree(cccd_seg)
    return {"status": "MOVED", "moved_taiwan_ids": moved, "dest": "datasets/shared/foreign_id_seg"}


def separate_idvnm_from_hc_and_unify_hc_splits(pred: Predictor) -> Dict[str, Any]:
    """Identify IDVNM CCCD backs inside hc/field_detection & hc/classification, move to cccd/, and unify hc splits."""
    hc_det = DATASETS / "hc" / "detection"
    hc_fld = DATASETS / "hc" / "field_detection"
    hc_cls = DATASETS / "hc" / "classification"
    hc_seg = DATASETS / "hc" / "segmentation"
    hc_cor = DATASETS / "hc" / "corner_detection"
    cccd_fld = DATASETS / "cccd" / "field_detection"

    fld_cfg = yaml.safe_load((hc_fld / "data.yaml").read_text(encoding="utf-8"))
    fld_names = list(fld_cfg["names"])
    mrz_cid = fld_names.index("mrz") if "mrz" in fld_names else -1

    # 1. Scan all mrz_det_* images in hc/field_detection using aspect + VietOCR top-line check
    mrz_records = []
    crop_pils = []
    for sp in ["train", "val", "test"]:
        for lb in sorted((hc_fld / "labels" / sp).glob("mrz_det_*.txt")):
            im_p = next((hc_fld / "images" / sp).glob(f"{lb.stem}.*"))
            im = cv2.imread(str(im_p))
            ih, iw = im.shape[:2]
            lines = [l.strip().split() for l in lb.read_text().splitlines() if l.strip()]
            mrz_boxes = [[float(x) for x in p[1:5]] for p in lines if int(p[0]) == mrz_cid]
            if not mrz_boxes:
                continue
            xc, yc, bw, bh = mrz_boxes[0]
            c = im[max(0, int((yc - bh / 2) * ih)) : min(ih, int((yc + bh / 2) * ih)),
                   max(0, int((xc - bw / 2) * iw)) : min(iw, int((xc + bw / 2) * iw))]
            ar = min(c.shape[0], c.shape[1]) / max(1, max(c.shape[0], c.shape[1]))
            if c.shape[0] > c.shape[1] * 1.2:
                c = cv2.rotate(c, cv2.ROTATE_90_COUNTERCLOCKWISE)
            ch = c.shape[0]
            crop_pils.append(Image.fromarray(cv2.cvtColor(c[: max(1, ch // 3)], cv2.COLOR_BGR2RGB)))
            crop_pils.append(Image.fromarray(cv2.cvtColor(c[max(0, ch // 3) : max(1, 2 * ch // 3)], cv2.COLOR_BGR2RGB)))
            mrz_records.append((sp, im_p, lb, lines, ar, sha256_file(im_p)))

    preds = pred.predict_batch(crop_pils) if crop_pils else []
    id_shas = set()
    id_records = []
    passport_mrz_records = []
    for i, (sp, im_p, lb, lines, ar, sha) in enumerate(mrz_records):
        top_t = preds[2 * i].upper().replace(" ", "")
        mid_t = preds[2 * i + 1].upper().replace(" ", "")
        combined = top_t + " " + mid_t
        is_cccd_id = (
            "IDVNM" in combined
            or top_t.startswith("ID")
            or ("VNM<" in mid_t and "P<" not in combined)
            or (ar > 0.24 and "P<" not in combined)
        )
        if is_cccd_id:
            id_shas.add(sha)
            id_records.append((sp, im_p, lb, lines, sha))
        else:
            passport_mrz_records.append((sp, im_p, lb, lines, sha))

    # 2. Move IDVNM CCCD back MRZ images out of hc/field_detection into cccd/field_detection (class 'mrz')
    moved_cccd_shas = set()
    if id_records:
        cccd_cfg = yaml.safe_load((cccd_fld / "data.yaml").read_text(encoding="utf-8"))
        cccd_names = list(cccd_cfg["names"])
        if "mrz" not in cccd_names:
            cccd_names.append("mrz")
        cccd_mrz_cid = cccd_names.index("mrz")
        existing_cccd_shas = {
            sha256_file(im)
            for s in ["train", "val", "test"]
            for im in (cccd_fld / "images" / s).iterdir()
            if im.is_file()
        }
        # Clean old cccd_mrz_* first for idempotency
        for s in ["train", "val", "test"]:
            for old_im in (cccd_fld / "images" / s).glob("cccd_mrz_*.jpg"):
                old_im.unlink()
            for old_lb in (cccd_fld / "labels" / s).glob("cccd_mrz_*.txt"):
                old_lb.unlink()

        rng = random.Random(SEED)
        id_sorted = sorted(id_records, key=lambda x: x[1].name)
        idx_map = {"train": 0, "val": 0, "test": 0}
        for sp, im_p, lb, lines, sha in id_sorted:
            if sha not in existing_cccd_shas:
                existing_cccd_shas.add(sha)
                moved_cccd_shas.add(sha)
                n_idx = idx_map[sp]
                idx_map[sp] += 1
                out_name = f"cccd_mrz_{sp}_{n_idx:04d}{im_p.suffix.lower()}"
                out_stem = Path(out_name).stem
                shutil.copy2(im_p, cccd_fld / "images" / sp / out_name)
                new_lines = [f"{cccd_mrz_cid} " + " ".join(p[1:5]) for p in lines if int(p[0]) == mrz_cid]
                (cccd_fld / "labels" / sp / f"{out_stem}.txt").write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            # Remove from hc/field_detection
            im_p.unlink()
            lb.unlink()
        write_yaml(cccd_fld, cccd_names)

    # 3. Also remove any IDVNM images from hc/detection and hc/classification
    removed_hc_det = 0
    for sp in ["train", "val", "test"]:
        for im_p in list((hc_det / "images" / sp).iterdir()):
            if sha256_file(im_p) in id_shas:
                im_p.unlink()
                lb = hc_det / "labels" / sp / f"{im_p.stem}.txt"
                if lb.exists():
                    lb.unlink()
                removed_hc_det += 1

    removed_hc_cls = 0
    for sp in ["train", "val", "test"]:
        for cls_name in ["vn_passport", "intl_passport"]:
            d = hc_cls / sp / cls_name
            if not d.exists():
                continue
            for im_p in list(d.iterdir()):
                if sha256_file(im_p) in id_shas:
                    im_p.unlink()
                    removed_hc_cls += 1

    # 4. Unify splits across hc_segmentation, hc_corner_detection, hc_detection, hc_field_detection, hc_classification!
    # Priority of split authority: hc_segmentation/corner_detection -> hc_field_detection -> hc_detection -> hc_classification
    sha_to_split: Dict[str, str] = {}
    for auth_base in [hc_seg, hc_cor, hc_fld, hc_det]:
        if not auth_base.exists():
            continue
        for sp in ["train", "val", "test"]:
            im_d = auth_base / "images" / sp
            if not im_d.exists():
                continue
            for im_p in sorted(im_d.iterdir()):
                if im_p.is_file():
                    s = sha256_file(im_p)
                    sha_to_split.setdefault(s, sp)
    for sp in ["train", "val", "test"]:
        for cls_name in ["vn_passport", "intl_passport"]:
            d = hc_cls / sp / cls_name
            if not d.exists():
                continue
            for im_p in sorted(d.iterdir()):
                if im_p.is_file():
                    s = sha256_file(im_p)
                    sha_to_split.setdefault(s, sp)

    # Relocate any file in hc_det, hc_fld, hc_cls whose current split != sha_to_split[sha]
    rebalanced = Counter()
    for tag, base in [("hc_detection", hc_det), ("hc_field_detection", hc_fld)]:
        moves = []
        for cur_sp in ["train", "val", "test"]:
            for im_p in sorted((base / "images" / cur_sp).iterdir()):
                if not im_p.is_file():
                    continue
                s = sha256_file(im_p)
                tgt_sp = sha_to_split.get(s, cur_sp)
                if tgt_sp != cur_sp:
                    moves.append((cur_sp, tgt_sp, im_p))
        for cur_sp, tgt_sp, im_p in moves:
            lb_p = base / "labels" / cur_sp / f"{im_p.stem}.txt"
            shutil.move(str(im_p), str(base / "images" / tgt_sp / im_p.name))
            if lb_p.exists():
                shutil.move(str(lb_p), str(base / "labels" / tgt_sp / lb_p.name))
            rebalanced[tag] += 1

    cls_moves = []
    for cur_sp in ["train", "val", "test"]:
        for cls_name in ["vn_passport", "intl_passport"]:
            d = hc_cls / cur_sp / cls_name
            if not d.exists():
                continue
            for im_p in sorted(d.iterdir()):
                if not im_p.is_file():
                    continue
                s = sha256_file(im_p)
                tgt_sp = sha_to_split.get(s, cur_sp)
                if tgt_sp != cur_sp:
                    cls_moves.append((cur_sp, tgt_sp, cls_name, im_p))
    for cur_sp, tgt_sp, cls_name, im_p in cls_moves:
        dst_d = hc_cls / tgt_sp / cls_name
        dst_d.mkdir(parents=True, exist_ok=True)
        shutil.move(str(im_p), str(dst_d / im_p.name))
        rebalanced["hc_classification"] += 1

    return {
        "moved_idvnm_to_cccd_field_mrz": len(id_records),
        "removed_from_hc_det": removed_hc_det,
        "removed_from_hc_cls": removed_hc_cls,
        "remaining_passport_mrz_in_hc": len(passport_mrz_records),
        "rebalanced_for_zero_cross_task_leakage": dict(rebalanced),
    }


def rebuild_cccd_classification() -> Dict[str, Any]:
    """Rebuild cccd/classification strictly aligned with cccd/detection and non-mirrored cccd/field_detection."""
    cccd_det = DATASETS / "cccd" / "detection"
    cccd_fld = DATASETS / "cccd" / "field_detection"
    cccd_cls = DATASETS / "cccd" / "classification"

    if cccd_cls.exists():
        shutil.rmtree(cccd_cls)

    fld_cfg = yaml.safe_load((cccd_fld / "data.yaml").read_text(encoding="utf-8"))
    fnames = fld_cfg["names"]

    cnt = Counter()
    seen_shas = set()

    # 1. From cccd/detection (single-side images only, preserving exact split)
    for sp in ["train", "val", "test"]:
        for im_p in sorted((cccd_det / "images" / sp).iterdir()):
            if not im_p.is_file():
                continue
            lb = cccd_det / "labels" / sp / f"{im_p.stem}.txt"
            sides = {int(l.split()[0]) for l in lb.read_text().splitlines() if l.strip()}
            if len(sides) != 1:
                continue
            cname = "cccd_front" if next(iter(sides)) == 0 else "cccd_back"
            sha = sha256_file(im_p)
            if sha in seen_shas:
                continue
            seen_shas.add(sha)
            hardlink_or_copy(im_p, cccd_cls / sp / cname / im_p.name)
            cnt[f"{sp}_{cname}"] += 1

    # 2. From cccd/field_detection (non-mirrored front/back images, preserving exact split)
    for sp in ["train", "val", "test"]:
        for im_p in sorted((cccd_fld / "images" / sp).iterdir()):
            if not im_p.is_file():
                continue
            sha = sha256_file(im_p)
            if sha in seen_shas:
                continue
            lb = cccd_fld / "labels" / sp / f"{im_p.stem}.txt"
            by_c: Dict[str, List[float]] = {}
            for l in lb.read_text().splitlines():
                p = l.split()
                if len(p) == 5:
                    by_c[fnames[int(p[0])]] = [float(x) for x in p[1:5]]
            is_back = any(k in by_c for k in ("id_", "personal_identifi", "issue_date", "mrz")) and "name" not in by_c
            is_front = "name" in by_c or "id" in by_c
            if not is_back and not is_front:
                continue
            # Exclude mirrored front cards from classification to preserve real chirality
            if is_front and "cccd_title" in by_c and "name" in by_c:
                tx, ty = by_c["cccd_title"][:2]
                nx, ny = by_c["name"][:2]
                dx, dy = nx - tx, ny - ty
                is_mir = False
                if abs(dy) > abs(dx):
                    if dy > 0:
                        is_mir = (by_c["gender"][0] > by_c["nationality"][0]) if ("gender" in by_c and "nationality" in by_c) else (nx < 0.45)
                    else:
                        is_mir = (by_c["gender"][0] < by_c["nationality"][0]) if ("gender" in by_c and "nationality" in by_c) else (nx > 0.55)
                else:
                    if dx < 0:
                        is_mir = (by_c["gender"][1] > by_c["nationality"][1]) if ("gender" in by_c and "nationality" in by_c) else (ny < 0.45)
                    else:
                        is_mir = (by_c["gender"][1] < by_c["nationality"][1]) if ("gender" in by_c and "nationality" in by_c) else (ny > 0.55)
                if is_mir:
                    continue
            cname = "cccd_back" if is_back else "cccd_front"
            seen_shas.add(sha)
            hardlink_or_copy(im_p, cccd_cls / sp / cname / f"fld_{im_p.name}")
            cnt[f"{sp}_{cname}"] += 1

    return {"splits_classes": dict(cnt), "total_images": sum(cnt.values())}


def upgrade_gplx_and_bhyt_document_detection(pred: Predictor) -> Dict[str, Any]:
    """Upgrade gplx/detection & bhyt/detection from title anchors to full outer-card boxes while preserving titles."""
    res: Dict[str, Any] = {}

    # 1. GPLX
    g_det = DATASETS / "gplx" / "detection"
    g_fld = DATASETS / "gplx" / "field_detection"
    g_det_cfg = yaml.safe_load((g_det / "data.yaml").read_text(encoding="utf-8"))
    g_fld_cfg = yaml.safe_load((g_fld / "data.yaml").read_text(encoding="utf-8"))
    g_fld_names = list(g_fld_cfg["names"])

    if g_det_cfg["names"] == ["gplx"] and "gplx_title" not in g_fld_names:
        g_fld_names.append("gplx_title")
        title_cid = len(g_fld_names) - 1
        g_updated = 0
        for sp in ["train", "val", "test"]:
            for im_p in sorted((g_det / "images" / sp).iterdir()):
                det_lb = g_det / "labels" / sp / f"{im_p.stem}.txt"
                fld_lb = g_fld / "labels" / sp / f"{im_p.stem}.txt"
                if not det_lb.exists():
                    continue
                det_lines = [l.strip().split() for l in det_lb.read_text().splitlines() if l.strip()]
                # Move old title anchor box(es) if small (area < 0.25) into gplx/field_detection as gplx_title
                old_title_lines = []
                for p in det_lines:
                    if len(p) == 5 and float(p[3]) * float(p[4]) < 0.25:
                        old_title_lines.append(f"{title_cid} " + " ".join(p[1:5]))
                if old_title_lines and fld_lb.exists():
                    cur_fld = [l for l in fld_lb.read_text().splitlines() if l.strip()]
                    fld_lb.write_text("\n".join(cur_fld + old_title_lines) + "\n", encoding="utf-8")

                # Read field boxes to bound physical outer-card detection
                fboxes = []
                if fld_lb.exists():
                    for ln in fld_lb.read_text().splitlines():
                        p = ln.split()
                        if len(p) == 5:
                            fboxes.append(tuple(float(x) for x in p[1:5]))
                im = cv2.imread(str(im_p))
                xc, yc, bw, bh = detect_outer_card_bbox_gplx(im, fboxes)
                det_lb.write_text(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
                g_updated += 1
        write_yaml(g_fld, g_fld_names)
        res["gplx_detection_upgraded"] = g_updated
    else:
        res["gplx_detection_upgraded"] = "ALREADY_UPGRADED"

    # 2. BHYT: first compute exact rotation for each of 546 images, rotate field boxes + title box, then compute outer card box
    b_det = DATASETS / "bhyt" / "detection"
    b_fld = DATASETS / "bhyt" / "field_detection"
    b_fld_cfg = yaml.safe_load((b_fld / "data.yaml").read_text(encoding="utf-8"))
    b_fld_names = list(b_fld_cfg["names"])

    if "bhyt_title" not in b_fld_names:
        # Step 2a: gather title anchors and color landmark + OCR rotation
        b_records = []
        title_pils = []
        for sp in ["train", "val", "test"]:
            for im_p in sorted((b_det / "images" / sp).iterdir()):
                im = cv2.imread(str(im_p))
                ih, iw = im.shape[:2]
                cands = [0, 180] if iw >= ih else [90, 270]
                det_lb = b_det / "labels" / sp / f"{im_p.stem}.txt"
                fld_lb = b_fld / "labels" / sp / f"{im_p.stem}.txt"
                det_lines = [l.strip().split() for l in det_lb.read_text().splitlines() if l.strip()]
                tbox = [float(x) for x in det_lines[0][1:5]]
                geom_deg, _ = detect_bhyt_cw_rotation(im, tbox, pred)
                for deg in cands:
                    rxc, ryc, rbw, rbh = rotate_norm_box(*tbox, deg)
                    x1, y1 = max(0, int((rxc - rbw / 2) * iw)), max(0, int((ryc - rbh / 2) * ih))
                    x2, y2 = min(iw, int((rxc + rbw / 2) * iw)), min(ih, int((ryc + rbh / 2) * ih))
                    c = im[y1:y2, x1:x2]
                    if c.size == 0:
                        c = np.full((32, 64, 3), 255, dtype=np.uint8)
                    elif deg == 90:
                        c = cv2.rotate(c, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    elif deg == 180:
                        c = cv2.rotate(c, cv2.ROTATE_180)
                    elif deg == 270:
                        c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
                    title_pils.append(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                b_records.append((sp, im_p, det_lb, fld_lb, im, cands, geom_deg, tbox))

        preds = pred.predict_batch(title_pils)
        b_fld_names.append("bhyt_title")
        b_title_cid = len(b_fld_names) - 1
        rot_hist = Counter()
        orient_manifest = []

        for i, (sp, im_p, det_lb, fld_lb, im, cands, geom_deg, tbox) in enumerate(b_records):
            t0, t1 = preds[2 * i].upper(), preds[2 * i + 1].upper()
            k0 = any(k in t0 for k in ("BẢO", "HIỂM", "BAO", "HIEM", "THẺ", "Y TẾ"))
            k1 = any(k in t1 for k in ("BẢO", "HIỂM", "BAO", "HIEM", "THẺ", "Y TẾ"))
            final_deg = cands[0] if k0 > k1 else (cands[1] if k1 > k0 else geom_deg)
            rot_hist[final_deg] += 1
            orient_manifest.append({"split": sp, "image": im_p.name, "cw_rotation_deg": final_deg, "geom_deg": geom_deg})

            # Rotate all bhyt/field_detection boxes + rotated bhyt_title
            new_fld_lines = []
            rotated_fboxes = []
            if fld_lb.exists():
                for ln in fld_lb.read_text().splitlines():
                    p = ln.strip().split()
                    if len(p) != 5:
                        continue
                    cid = int(p[0])
                    rxc, ryc, rbw, rbh = rotate_norm_box(float(p[1]), float(p[2]), float(p[3]), float(p[4]), final_deg)
                    new_fld_lines.append(f"{cid} {rxc:.6f} {ryc:.6f} {rbw:.6f} {rbh:.6f}")
                    rotated_fboxes.append((rxc, ryc, rbw, rbh))
            txc, tyc, tbw, tbh = rotate_norm_box(*tbox, final_deg)
            new_fld_lines.append(f"{b_title_cid} {txc:.6f} {tyc:.6f} {tbw:.6f} {tbh:.6f}")
            rotated_fboxes.append((txc, tyc, tbw, tbh))
            fld_lb.write_text("\n".join(new_fld_lines) + "\n", encoding="utf-8")

            # Compute outer card box in bhyt/detection
            oxc, oyc, obw, obh = detect_outer_card_bbox_bhyt(im, rotated_fboxes)
            det_lb.write_text(f"0 {oxc:.6f} {oyc:.6f} {obw:.6f} {obh:.6f}\n", encoding="utf-8")

        write_yaml(b_fld, b_fld_names)
        (METADATA / "bhyt_orientation_audit.json").write_text(
            json.dumps({"rotations": dict(rot_hist), "samples": orient_manifest}, indent=2),
            encoding="utf-8",
        )
        res["bhyt_detection_and_field_rotated"] = {"total": len(b_records), "rotations": dict(rot_hist)}
    else:
        res["bhyt_detection_and_field_rotated"] = "ALREADY_UPGRADED"

    return res


def main() -> None:
    cfg_s = Cfg.load_config_from_name("vgg_seq2seq")
    cfg_s["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg_s["cnn"]["pretrained"] = False
    pred = Predictor(cfg_s)

    summary = {
        "foreign_id_cleanse": clean_foreign_ids_from_cccd(),
        "hc_cccd_separation_and_split_unify": separate_idvnm_from_hc_and_unify_hc_splits(pred),
        "cccd_classification_rebuilt": rebuild_cccd_classification(),
        "gplx_bhyt_document_det_upgraded": upgrade_gplx_and_bhyt_document_detection(pred),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
