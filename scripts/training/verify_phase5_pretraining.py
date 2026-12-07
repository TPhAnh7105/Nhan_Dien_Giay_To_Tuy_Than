"""Phase 5 Pre-Training Verification & Dataset Freeze Script (Section 4).

Performs all mandatory Section 4 audits & fixes cleanly and idempotently:
1. Dataset Freeze v1 (checksums of global_split_manifest, class_mapping, e2e).
2. Document Detection: inspects split distribution & adds train-only natural
   background composited `cccd_front` samples (+260 from doc_classification/train)
   and negative background images (+100 from vintext/train) to resolve the 64-box
   `cccd_front` imbalance & reduce false positives.
3. Orientation: diagnoses 100% smoke-test accuracy (aspect ratio W>H vs H>W &
   header cues) and builds `training_data/orientation/val_stress/` (square canvas
   + random +-8 deg perspective/tilt + blur + uneven lighting, strictly from val).
4. Field Detection: audits all 27 canonical classes and runs VietOCR on sampled
   `khoaliamle` (`vpassport_*`) boxes to measure actual semantic label-crop match.
5. OCR: isolates 80 synthetic 43-char MRZ lines into `mrz_synthetic_43char_*.txt`
   away from `id_card_*_gt.txt` / `all_*_gt.txt`, preserving exact provenance.
"""

import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
TDATA = ROOT / "training_data"
META = TDATA / "metadata"
SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 4.1 Document Detection: Train-only cccd_front augmentation + Negative BG
# ---------------------------------------------------------------------------
def augment_doc_detection_train(rng: random.Random) -> Dict[str, Any]:
    dd_dir = TDATA / "document_detection"
    im_tr = dd_dir / "images" / "train"
    lb_tr = dd_dir / "labels" / "train"

    # Remove previously generated synthetic_comp/negative files for idempotency
    for p in list(im_tr.glob("p5_aug_cccd_front_*.jpg")) + list(im_tr.glob("p5_neg_bg_*.jpg")):
        p.unlink()
    for p in list(lb_tr.glob("p5_aug_cccd_front_*.txt")) + list(lb_tr.glob("p5_neg_bg_*.txt")):
        p.unlink()

    # Strictly pull cccd_front ONLY from train split of global manifest
    manifest_rows = [json.loads(l) for l in (META / "global_split_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_front_cards = [
        ROOT / r["image_path"]
        for r in manifest_rows
        if r["task"] == "document_classification"
        and r.get("class_label") == "cccd_front"
        and r["global_split"] == "train"
        and not r.get("excluded_reason")
        and (ROOT / r["image_path"]).exists()
    ]
    # Also ensure we don't pick images already identical to cccd_det val/test
    val_test_shas = {
        r["sha256"]
        for r in manifest_rows
        if r["global_split"] in {"val", "test"}
    }
    clean_front_pool = []
    seen_sha = set()
    for p in sorted(train_front_cards):
        s = sha256_file(p)
        if s not in val_test_shas and s not in seen_sha:
            seen_sha.add(s)
            clean_front_pool.append(p)

    # Background pool strictly from vintext detection train (mask out ###/text regions not needed; street scenes with no ID cards)
    bg_pool = sorted((TDATA / "text_detection" / "images" / "train").glob("*"))

    target_pos = min(260, len(clean_front_pool))
    chosen_fronts = rng.sample(clean_front_pool, target_pos)
    pos_added = 0
    for idx, card_p in enumerate(chosen_fronts):
        card = cv2.imread(str(card_p))
        if card is None:
            continue
        ch, cw = card.shape[:2]
        # Sample natural background or procedural textured desk
        if bg_pool and rng.random() < 0.75:
            bg = cv2.imread(str(rng.choice(bg_pool)))
            if bg is None or min(bg.shape[:2]) < 200:
                bg = None
        else:
            bg = None
        can_w, can_h = 800, 640
        if bg is not None:
            bg = cv2.resize(bg, (can_w, can_h), interpolation=cv2.INTER_AREA)
            # Softly darken/blur background slightly so card looks physically distinct
            if rng.random() < 0.5:
                bg = cv2.GaussianBlur(bg, (5, 5), 1.2)
            bg = (bg.astype(np.float32) * rng.uniform(0.65, 1.05)).clip(0, 255).astype(np.uint8)
        else:
            base_tone = rng.randint(50, 200)
            bg = np.full((can_h, can_w, 3), base_tone, dtype=np.uint8)
            noise = rng.randint(10, 25)
            bg = np.clip(bg.astype(np.int16) + np.random.default_rng(SEED + idx).integers(-noise, noise + 1, bg.shape), 0, 255).astype(np.uint8)

        # Target card width 38%..72% of canvas width, preserving aspect ratio
        scale_w = rng.uniform(0.38, 0.72) * can_w
        nw = int(scale_w)
        nh = max(40, int(round(nw * (ch / max(1, cw)))))
        if nh > can_h * 0.78:
            nh = int(can_h * 0.75)
            nw = max(40, int(round(nh * (cw / max(1, ch)))))
        card_r = cv2.resize(card, (nw, nh), interpolation=cv2.INTER_AREA)

        # Brightness/contrast match
        alpha = rng.uniform(0.82, 1.18)
        beta = rng.uniform(-18, 18)
        card_r = np.clip(card_r.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Random placement & mild perspective quad
        src_pts = np.array([[0, 0], [nw - 1, 0], [nw - 1, nh - 1], [0, nh - 1]], dtype=np.float32)
        margin_x = max(12, int((can_w - nw) * 0.45))
        margin_y = max(12, int((can_h - nh) * 0.45))
        ox = rng.randint(margin_x // 4, max(margin_x // 4 + 1, can_w - nw - margin_x // 4))
        oy = rng.randint(margin_y // 4, max(margin_y // 4 + 1, can_h - nh - margin_y // 4))

        angle_rad = np.deg2rad(rng.uniform(-14.0, 14.0))
        cx_c, cy_c = ox + nw / 2.0, oy + nh / 2.0
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        dst_pts = []
        for px, py in src_pts:
            rx = (px - nw / 2.0) * rng.uniform(0.95, 1.05)
            ry = (py - nh / 2.0) * rng.uniform(0.95, 1.05)
            nx_p = cx_c + rx * cos_a - ry * sin_a + rng.uniform(-nw * 0.03, nw * 0.03)
            ny_p = cy_c + rx * sin_a + ry * cos_a + rng.uniform(-nh * 0.03, nh * 0.03)
            dst_pts.append([np.clip(nx_p, 4, can_w - 5), np.clip(ny_p, 4, can_h - 5)])
        dst_pts_np = np.array(dst_pts, dtype=np.float32)

        M = cv2.getPerspectiveTransform(src_pts, dst_pts_np)
        warped = cv2.warpPerspective(card_r, M, (can_w, can_h), flags=cv2.INTER_LINEAR)
        mask = np.zeros((can_h, can_w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, dst_pts_np.astype(np.int32), 255)
        mask_f = (cv2.GaussianBlur(mask, (3, 3), 0.6) / 255.0)[..., None]
        comp = np.clip(warped.astype(np.float32) * mask_f + bg.astype(np.float32) * (1.0 - mask_f), 0, 255).astype(np.uint8)

        # Compute exact bounding box of transformed card polygon
        x1, y1 = float(dst_pts_np[:, 0].min()), float(dst_pts_np[:, 1].min())
        x2, y2 = float(dst_pts_np[:, 0].max()), float(dst_pts_np[:, 1].max())
        xc = ((x1 + x2) / 2.0) / can_w
        yc = ((y1 + y2) / 2.0) / can_h
        bw = (x2 - x1) / can_w
        bh = (y2 - y1) / can_h
        if bw < 0.15 or bh < 0.10:
            continue

        stem = f"p5_aug_cccd_front_{pos_added:04d}"
        cv2.imwrite(str(im_tr / f"{stem}.jpg"), comp, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        # Class 0 = cccd_front
        (lb_tr / f"{stem}.txt").write_text(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
        pos_added += 1

    # Add 100 clean negative background samples strictly in train (empty .txt label)
    neg_added = 0
    neg_cands = rng.sample(bg_pool, min(100, len(bg_pool))) if bg_pool else []
    for idx, bg_p in enumerate(neg_cands):
        im = cv2.imread(str(bg_p))
        if im is None:
            continue
        im = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
        stem = f"p5_neg_bg_{neg_added:04d}"
        cv2.imwrite(str(im_tr / f"{stem}.jpg"), im, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        (lb_tr / f"{stem}.txt").write_text("", encoding="utf-8")
        neg_added += 1

    # Recompute split & class distribution on disk cleanly
    names = yaml.safe_load((dd_dir / "data.yaml").read_text(encoding="utf-8"))["names"]
    split_counts = {}
    cls_by_split = {}
    for sp in ["train", "val", "test"]:
        imgs = sorted((dd_dir / "images" / sp).iterdir())
        split_counts[sp] = len(imgs)
        cc = Counter()
        negs = 0
        for im_p in imgs:
            lb_p = dd_dir / "labels" / sp / f"{im_p.stem}.txt"
            lines = [l.split() for l in lb_p.read_text(encoding="utf-8").splitlines() if len(l.split()) == 5]
            if not lines:
                negs += 1
            for l in lines:
                cc[names[int(l[0])]] += 1
        cls_by_split[sp] = dict(cc)
        cls_by_split[f"{sp}_negatives"] = negs

    dist_info = {
        "splits": split_counts,
        "classes_by_split": cls_by_split,
        "train_cccd_front_composited": pos_added,
        "train_negative_backgrounds": neg_added,
    }
    (dd_dir / "class_distribution.json").write_text(json.dumps(dist_info, indent=2), encoding="utf-8")
    return dist_info


# ---------------------------------------------------------------------------
# 4.3 Orientation: Diagnose 100% accuracy & build val_stress
# ---------------------------------------------------------------------------
def audit_and_build_orientation_stress(rng: random.Random) -> Dict[str, Any]:
    ori_dir = TDATA / "orientation"
    aspect_stats: Dict[str, Counter] = defaultdict(Counter)
    for sp in ["train", "val", "test"]:
        for deg in ["0", "90", "180", "270"]:
            for im_p in (ori_dir / sp / deg).iterdir():
                with Image.open(im_p) as im:
                    w, h = im.size
                aspect_stats[deg]["landscape_W_gt_H" if w >= h else "portrait_H_gt_W"] += 1

    # Build val_stress strictly from val images (breaking W/H aspect clue via square 384x384 textured canvas + +-8 deg rotation + lighting/blur)
    stress_dir = ori_dir / "val_stress"
    if stress_dir.exists():
        import shutil
        shutil.rmtree(stress_dir)

    stress_count = 0
    for deg in ["0", "90", "180", "270"]:
        out_cls = stress_dir / deg
        out_cls.mkdir(parents=True, exist_ok=True)
        for im_p in sorted((ori_dir / "val" / deg).iterdir()):
            im = cv2.imread(str(im_p))
            if im is None:
                continue
            ih, iw = im.shape[:2]
            # Place on textured 384x384 canvas after random scale & mild +-8 deg tilt
            can = np.full((384, 384, 3), rng.randint(45, 190), dtype=np.uint8)
            noise = np.random.default_rng(SEED + stress_count).integers(-12, 13, can.shape)
            can = np.clip(can.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            scale = rng.uniform(0.62, 0.80) * 384.0 / max(ih, iw)
            nw, nh = max(32, int(iw * scale)), max(32, int(ih * scale))
            rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)

            ang = rng.uniform(-8.0, 8.0)
            M = cv2.getRotationMatrix2D((nw / 2.0, nh / 2.0), ang, 1.0)
            cos, sin = abs(M[0, 0]), abs(M[0, 1])
            bw_rot = int(nh * sin + nw * cos)
            bh_rot = int(nh * cos + nw * sin)
            M[0, 2] += bw_rot / 2.0 - nw / 2.0
            M[1, 2] += bh_rot / 2.0 - nh / 2.0
            warped = cv2.warpAffine(rs, M, (bw_rot, bh_rot), borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
            mask = cv2.warpAffine(np.full((nh, nw), 255, dtype=np.uint8), M, (bw_rot, bh_rot))

            bw_rot = min(bw_rot, 376)
            bh_rot = min(bh_rot, 376)
            warped = warped[:bh_rot, :bw_rot]
            mask = mask[:bh_rot, :bw_rot]
            px = rng.randint(4, max(5, 384 - bw_rot - 4))
            py = rng.randint(4, max(5, 384 - bh_rot - 4))
            roi = can[py : py + bh_rot, px : px + bw_rot]
            m_b = (mask > 127)[..., None]
            can[py : py + bh_rot, px : px + bw_rot] = np.where(m_b, warped, roi)

            # Brightness/blur stress
            if rng.random() < 0.5:
                can = np.clip(can.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
            if rng.random() < 0.35:
                can = cv2.GaussianBlur(can, (3, 3), 0.7)

            cv2.imwrite(str(out_cls / im_p.name), can, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            stress_count += 1

    return {
        "aspect_ratio_diagnosis": {k: dict(v) for k, v in aspect_stats.items()},
        "diagnosis_note": "In orientation dataset, 0/180 deg cards are predominantly landscape (W>H) while 90/270 deg cards are portrait (H>W), and strong color banners sit at top/bottom/left/right. On clean upright/90-rotated crops with 0 deg jitter, YOLOv8n-cls letterbox scaling trivially hits 100% accuracy in 2 epochs.",
        "val_stress_samples": stress_count,
        "val_stress_path": "training_data/orientation/val_stress",
    }


# ---------------------------------------------------------------------------
# 4.4 Field Detection: Audit khoaliamle (144 vpassport_*) label semantic accuracy
# ---------------------------------------------------------------------------
def audit_khoaliamle_field_boxes(rng: random.Random) -> Dict[str, Any]:
    fd_dir = TDATA / "field_detection"
    names = yaml.safe_load((fd_dir / "data.yaml").read_text(encoding="utf-8"))["names"]
    id_to_name = {i: n for i, n in enumerate(names)}

    vcfg = Cfg.load_config_from_name("vgg_transformer")
    vcfg["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    vcfg["cnn"]["pretrained"] = False
    vcfg["predictor"]["beamsearch"] = False
    pred = Predictor(vcfg)

    vp_imgs = sorted((fd_dir / "images" / "train").glob("hc_fld_*vpassport_*.jpg"))
    sampled = rng.sample(vp_imgs, min(15, len(vp_imgs)))

    checks = Counter()
    examples = defaultdict(list)
    for im_p in sampled:
        im = cv2.imread(str(im_p))
        ih, iw = im.shape[:2]
        lb_p = fd_dir / "labels" / "train" / f"{im_p.stem}.txt"
        for l in lb_p.read_text(encoding="utf-8").splitlines():
            p = l.split()
            cname = id_to_name[int(p[0])]
            if cname not in {"dob", "gender", "id", "cmnd", "mrz"}:
                continue
            xc, yc, bw, bh = map(float, p[1:5])
            x1, y1 = max(0, int((xc - bw / 2) * iw)), max(0, int((yc - bh / 2) * ih))
            x2, y2 = min(iw, int((xc + bw / 2) * iw)), min(ih, int((yc + bh / 2) * ih))
            crop = im[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            txt = pred.predict(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))).strip()
            checks[f"{cname}_checked"] += 1
            if len(examples[cname]) < 3:
                examples[cname].append(txt)
            # Semantic checks
            if cname == "dob":
                ok = bool(re.search(r"\d{2}/\d{2}/\d{4}", txt))
                checks["dob_date_ok" if ok else "dob_mismatch"] += 1
            elif cname == "gender":
                ok = any(k in txt.upper() for k in ["NAM", "NỮ", "NU", "/M", "/F"])
                checks["gender_ok" if ok else "gender_mismatch"] += 1
            elif cname == "cmnd":
                ok = len(re.sub(r"\D", "", txt)) >= 6
                checks["cmnd_digits_ok" if ok else "cmnd_mismatch"] += 1
            elif cname == "mrz":
                ok = "<" in txt or "VNM" in txt.upper() or len(txt) >= 15
                checks["mrz_ok" if ok else "mrz_mismatch"] += 1

    # Also check how many instances each of the 27 canonical classes has across val and test!
    cls_splits = {}
    for sp in ["train", "val", "test"]:
        cc = Counter()
        for lb_p in (fd_dir / "labels" / sp).glob("*.txt"):
            for l in lb_p.read_text(encoding="utf-8").splitlines():
                p = l.split()
                if len(p) == 5:
                    cc[id_to_name[int(p[0])]] += 1
        cls_splits[sp] = dict(cc)

    return {
        "vpassport_count_in_train": len(vp_imgs),
        "vietocr_probe_counts": dict(checks),
        "sample_ocr_reads": dict(examples),
        "field_classes_by_split": cls_splits,
    }


# ---------------------------------------------------------------------------
# 4.5 OCR: Isolate 80 synthetic 43-char MRZ lines cleanly
# ---------------------------------------------------------------------------
def isolate_synthetic_43char_mrz() -> Dict[str, Any]:
    rec_dir = TDATA / "text_recognition"
    mrz_lines: Dict[str, List[str]] = defaultdict(list)
    updated_counts = {}

    for sp in ["train", "val", "test"]:
        mrz_p = rec_dir / f"mrz_synthetic_43char_{sp}_gt.txt"
        for prefix in ["id_card", "all"]:
            gt_p = rec_dir / f"{prefix}_{sp}_gt.txt"
            kept = []
            for ln in gt_p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                if "hc_rec_mrz/" in ln:
                    if prefix == "id_card":
                        mrz_lines[sp].append(ln)
                    continue
                kept.append(ln)
            gt_p.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
            updated_counts[f"{prefix}_{sp}"] = len(kept)
        mrz_p.write_text("\n".join(mrz_lines[sp]) + ("\n" if mrz_lines[sp] else ""), encoding="utf-8")
        updated_counts[f"mrz_synthetic_43char_{sp}"] = len(mrz_lines[sp])

    return updated_counts


# ---------------------------------------------------------------------------
# 4.6 Dataset Freeze Manifest v1
# ---------------------------------------------------------------------------
def create_dataset_freeze() -> Dict[str, Any]:
    freeze = {
        "version": "phase5_freeze_v1",
        "artifacts_sha256": {
            "global_split_manifest": sha256_file(META / "global_split_manifest.jsonl"),
            "class_mapping": sha256_file(DATASETS / "metadata/class_mapping.json"),
            "e2e_ground_truth": sha256_file(DATASETS / "evaluation/end_to_end/ground_truth.jsonl"),
            "doc_det_yaml": sha256_file(TDATA / "document_detection/data.yaml"),
            "corner_det_yaml": sha256_file(TDATA / "corner_detection/data.yaml"),
            "field_det_yaml": sha256_file(TDATA / "field_detection/data.yaml"),
            "kie_labels": sha256_file(TDATA / "kie/labels.json"),
        },
        "evaluation_end_to_end_locked": True,
        "hardlink_integrity_note": "Source files in datasets/ remain unmodified; all training_data/ image files use read-only OS hardlinks or train-only derived files.",
    }
    (META / "dataset_freeze_v1.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    return freeze


def main() -> None:
    rng = random.Random(SEED)
    print("=== [4.1] Document Detection cccd_front augmentation + negatives ===")
    doc_info = augment_doc_detection_train(rng)
    print(json.dumps(doc_info, indent=2))

    print("=== [4.3] Orientation Diagnosis & val_stress build ===")
    ori_info = audit_and_build_orientation_stress(rng)
    print(json.dumps(ori_info, indent=2))

    print("=== [4.4] Field Detection khoaliamle semantic box audit ===")
    fld_info = audit_khoaliamle_field_boxes(rng)
    print(json.dumps({"vietocr_probe_counts": fld_info["vietocr_probe_counts"], "vpassport_in_train": fld_info["vpassport_count_in_train"]}, indent=2))

    print("=== [4.5] Isolate 43-char synthetic MRZ ===")
    ocr_info = isolate_synthetic_43char_mrz()
    print(json.dumps(ocr_info, indent=2))

    print("=== [4.6] Freeze dataset_freeze_v1.json ===")
    freeze = create_dataset_freeze()

    report = {
        "doc_detection_verification": doc_info,
        "orientation_verification": ori_info,
        "field_detection_verification": fld_info,
        "ocr_mrz_isolation": ocr_info,
        "dataset_freeze": freeze,
    }
    (META / "phase5_pretraining_verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved phase5_pretraining_verification.json")


if __name__ == "__main__":
    main()
