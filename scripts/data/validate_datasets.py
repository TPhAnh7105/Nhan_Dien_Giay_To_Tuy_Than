"""Validate all datasets in the unified datasets/ structure.

Checks:
- Image readability (PIL verify)
- Annotation existence, strict 5-token YOLO bbox / seg polygon / 4-corner pose bounds [0, 1]
- 1-to-1 image and label correspondence
- Exact duplicate detection via SHA-256
- Near-duplicate detection via 256-bit dHash
- Cross-split leakage across train/val/test
- BIO NER token/tag alignment and UTF-8 encoding
- Classification ImageFolder & OCR crop gt.txt / unlabeled_manifest correspondence
Outputs: datasets/metadata/dataset_audit.json
"""

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
AUDIT_PATH = DATASETS / "metadata" / "dataset_audit.json"


def dir_size_mb(path: Path) -> float:
    total = 0
    stack = [str(path)]
    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            for e in it:
                if e.name == ".git":
                    continue
                if e.is_dir(follow_symlinks=False):
                    stack.append(e.path)
                else:
                    total += e.stat(follow_symlinks=False).st_size
    return round(total / (1024 * 1024), 2)


def verify_and_hash(path: Path) -> Tuple[bool, str, str]:
    """Verify readability and return (ok, sha256_hex, dhash_256bit_hex)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    sha = h.hexdigest()
    try:
        with Image.open(path) as img:
            gray = img.convert("L").resize((17, 16), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.int16)
            diff = arr[:, 1:] > arr[:, :-1]
            dhash = np.packbits(diff.flatten()).tobytes().hex()
        return True, sha, dhash
    except Exception:
        return False, sha, ""


def _hash_worker(args: Tuple[str, Path]) -> Tuple[str, str, bool, str, str]:
    sp, im = args
    ok, sha, dh = verify_and_hash(im)
    return sp, im.name, ok, sha, dh


def audit_yolo_detection(base: Path, name: str) -> Dict[str, Any]:
    cfg = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))
    splits: Dict[str, Any] = {}
    sha_map: Dict[str, List[str]] = {}
    dhash_map: Dict[str, List[str]] = {}
    bad_images = bad_annotations = empty_labels = total_images = 0
    class_dist: Counter = Counter()

    for sp in ["train", "val", "test"]:
        sp_img_dir = base / "images" / sp
        sp_lbl_dir = base / "labels" / sp
        if not sp_img_dir.exists():
            continue
        imgs = sorted(p for p in sp_img_dir.iterdir() if p.is_file())
        lbls = sorted(p for p in sp_lbl_dir.iterdir() if p.is_file()) if sp_lbl_dir.exists() else []
        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}
        sp_bad_img = sp_bad_ann = sp_empty = 0

        with ThreadPoolExecutor(max_workers=8) as ex:
            for _, im_name, ok, sha, dh in ex.map(_hash_worker, [(sp, im) for im in imgs]):
                total_images += 1
                if not ok:
                    bad_images += 1
                    sp_bad_img += 1
                sha_map.setdefault(sha, []).append(f"{sp}/{im_name}")
                if dh:
                    dhash_map.setdefault(dh, []).append(f"{sp}/{im_name}")

        for lb in lbls:
            lines = [ln.strip() for ln in lb.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_labels += 1
                sp_empty += 1
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    bad_annotations += 1
                    sp_bad_ann += 1
                    continue
                try:
                    cid = int(parts[0])
                    coords = [float(v) for v in parts[1:5]]
                except ValueError:
                    bad_annotations += 1
                    sp_bad_ann += 1
                    continue
                if cid < 0 or cid >= cfg["nc"] or not all(0.0 <= c <= 1.0 for c in coords) or coords[2] <= 0 or coords[3] <= 0:
                    bad_annotations += 1
                    sp_bad_ann += 1
                else:
                    class_dist[cfg["names"][cid]] += 1

        splits[sp] = {
            "images": len(imgs),
            "labels": len(lbls),
            "missing_labels": len(img_stems - lbl_stems),
            "extra_labels": len(lbl_stems - img_stems),
            "bad_images": sp_bad_img,
            "empty_labels": sp_empty,
            "bad_annotations": sp_bad_ann,
        }

    sha_dups = [v for v in sha_map.values() if len(v) > 1]
    sha_leak = [v for v in sha_dups if len({x.split("/")[0] for x in v}) > 1]
    dh_dups = [v for v in dhash_map.values() if len(v) > 1]
    dh_leak = [v for v in dh_dups if len({x.split("/")[0] for x in v}) > 1]
    return {
        "name": name,
        "path": str(base.relative_to(ROOT)).replace("\\", "/"),
        "size_mb": dir_size_mb(base),
        "total_images": total_images,
        "num_classes": cfg["nc"],
        "classes": cfg["names"],
        "splits": splits,
        "bad_images": bad_images,
        "empty_labels": empty_labels,
        "bad_annotations": bad_annotations,
        "sha256_duplicate_groups": len(sha_dups),
        "sha256_cross_split_leakage_groups": len(sha_leak),
        "perceptual_near_dup_groups": len(dh_dups),
        "perceptual_cross_split_leakage_groups": len(dh_leak),
        "class_distribution": dict(sorted(class_dist.items())),
    }


def audit_yolo_pose_or_seg(base: Path, name: str, mode: str) -> Dict[str, Any]:
    cfg = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))
    splits = {}
    sha_map: Dict[str, List[str]] = {}
    bad_images = bad_annotations = total_images = 0

    for sp in ["train", "val", "test"]:
        sp_dir = base / "images" / sp
        lbl_dir = base / "labels" / sp
        if not sp_dir.exists():
            continue
        imgs = sorted(p for p in sp_dir.iterdir() if p.is_file())
        lbls = sorted(p for p in lbl_dir.iterdir() if p.is_file()) if lbl_dir.exists() else []
        sp_bad = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            for _, im_name, ok, sha, _ in ex.map(_hash_worker, [(sp, im) for im in imgs]):
                total_images += 1
                if not ok:
                    bad_images += 1
                    sp_bad += 1
                sha_map.setdefault(sha, []).append(f"{sp}/{im_name}")
        sp_bad_ann = 0
        for lb in lbls:
            for ln in lb.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if not parts:
                    continue
                vals = [float(v) for v in parts[1:]]
                if mode == "pose":
                    if len(vals) != 16:
                        bad_annotations += 1
                        sp_bad_ann += 1
                        continue
                    coords = vals[:4] + [vals[4 + 3 * i] for i in range(4)] + [vals[5 + 3 * i] for i in range(4)]
                    if not all(0.0 <= c <= 1.0 for c in coords):
                        bad_annotations += 1
                        sp_bad_ann += 1
                else:
                    if len(vals) < 6 or len(vals) % 2 != 0 or not all(0.0 <= c <= 1.0 for c in vals):
                        bad_annotations += 1
                        sp_bad_ann += 1
        splits[sp] = {"images": len(imgs), "labels": len(lbls), "bad_images": sp_bad, "bad_annotations": sp_bad_ann}

    sha_dups = [v for v in sha_map.values() if len(v) > 1]
    return {
        "name": name,
        "path": str(base.relative_to(ROOT)).replace("\\", "/"),
        "size_mb": dir_size_mb(base),
        "total_images": total_images,
        "num_classes": cfg["nc"],
        "classes": cfg["names"],
        "splits": splits,
        "bad_images": bad_images,
        "bad_annotations": bad_annotations,
        "sha256_duplicate_groups": len(sha_dups),
    }


def audit_imagefolder(base: Path, name: str) -> Dict[str, Any]:
    splits: Dict[str, Any] = {}
    class_dist: Counter = Counter()
    sha_map: Dict[str, List[str]] = {}
    bad_images = total_images = 0

    for sp in ["train", "val", "test"]:
        sp_dir = base / sp
        if not sp_dir.exists():
            continue
        sp_cnt = 0
        imgs_to_check = []
        for cls_dir in sorted(sp_dir.iterdir()):
            if cls_dir.is_dir():
                for im in sorted(cls_dir.iterdir()):
                    if im.is_file():
                        imgs_to_check.append((cls_dir.name, im))
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(lambda arg: (arg[0], arg[1].name, *verify_and_hash(arg[1])), imgs_to_check))
        for cname, im_name, ok, sha, _ in results:
            total_images += 1
            sp_cnt += 1
            class_dist[cname] += 1
            if not ok:
                bad_images += 1
            sha_map.setdefault(sha, []).append(f"{sp}/{cname}/{im_name}")
        splits[sp] = sp_cnt

    sha_dups = [v for v in sha_map.values() if len(v) > 1]
    sha_leak = [v for v in sha_dups if len({x.split("/")[0] for x in v}) > 1]
    return {
        "name": name,
        "path": str(base.relative_to(ROOT)).replace("\\", "/"),
        "size_mb": dir_size_mb(base),
        "total_images": total_images,
        "classes": sorted(class_dist.keys()),
        "splits": splits,
        "class_distribution": dict(sorted(class_dist.items())),
        "bad_images": bad_images,
        "sha256_duplicate_groups": len(sha_dups),
        "sha256_cross_split_leakage_groups": len(sha_leak),
    }


def audit_kie_jsonl(base: Path, name: str) -> Dict[str, Any]:
    labels_json = json.loads((base / "labels.json").read_text(encoding="utf-8"))
    valid_labels = set(labels_json["labels"])
    splits = {}
    total_samples = bad_annotations = 0
    tag_dist: Counter = Counter()

    for sp in ["train", "val", "test"]:
        fpath = base / f"{sp}.jsonl"
        if not fpath.exists():
            continue
        data = [json.loads(ln) for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        mismatch = invalid_tag = 0
        for row in data:
            total_samples += 1
            toks = row.get("tokens", [])
            tags = row.get("ner_tags", [])
            if len(toks) != len(tags):
                mismatch += 1
                bad_annotations += 1
            for t in tags:
                if t not in valid_labels:
                    invalid_tag += 1
                    bad_annotations += 1
                tag_dist[t] += 1
        splits[sp] = {"samples": len(data), "mismatch": mismatch, "invalid_tags": invalid_tag}

    # Count optional extra JSONL files (e.g., international / extra VN passport KIE)
    extra_files = {}
    for jf in sorted(base.rglob("*.jsonl")):
        if jf.parent == base and jf.stem in {"train", "val", "test"}:
            continue
        rows = [json.loads(ln) for ln in jf.read_text(encoding="utf-8").splitlines() if ln.strip()]
        extra_files[str(jf.relative_to(base)).replace("\\", "/")] = len(rows)

    return {
        "name": name,
        "path": str(base.relative_to(ROOT)).replace("\\", "/"),
        "size_mb": dir_size_mb(base),
        "total_samples": total_samples,
        "extra_jsonl_samples": extra_files,
        "total_with_extra": total_samples + sum(extra_files.values()),
        "num_labels": len(labels_json["labels"]),
        "labels": labels_json["labels"],
        "splits": splits,
        "bad_annotations": bad_annotations,
        "tag_distribution": dict(sorted(tag_dist.items())),
    }


def audit_vintext(base: Path) -> Dict[str, Any]:
    det_dir = base / "detection"
    rec_dir = base / "recognition"
    splits = {}
    bad_images = bad_annotations = total_images = total_instances = masked_instances = 0
    sha_map: Dict[str, List[str]] = {}

    for sp in ["train", "val", "test"]:
        det_txt = det_dir / f"{sp}_det.txt"
        img_dir = det_dir / "images" / sp
        imgs = sorted(p for p in img_dir.iterdir() if p.is_file()) if img_dir.exists() else []
        sp_bad_im = sp_missing = sp_inst = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            for _, im_name, ok, sha, _ in ex.map(_hash_worker, [(sp, im) for im in imgs]):
                total_images += 1
                if not ok:
                    bad_images += 1
                    sp_bad_im += 1
                sha_map.setdefault(sha, []).append(f"{sp}/{im_name}")
        if det_txt.exists():
            for ln in det_txt.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                im_rel, anns_raw = ln.split("\t", 1)
                if not (det_dir / im_rel).exists():
                    sp_missing += 1
                anns = json.loads(anns_raw)
                for a in anns:
                    sp_inst += 1
                    total_instances += 1
                    if a.get("transcription", "").strip() == "###":
                        masked_instances += 1
        splits[sp] = {"images": len(imgs), "missing_files": sp_missing, "bad_images": sp_bad_im, "text_instances": sp_inst}

    rec_crops = 0
    rec_missing = 0
    rec_splits = {}
    for sp in ["train", "val", "test"]:
        gt = rec_dir / sp / "gt.txt"
        if gt.exists():
            lines = [ln for ln in gt.read_text(encoding="utf-8").splitlines() if ln.strip()]
            im_cnt = len(list((rec_dir / sp / "images").glob("*")))
            rec_crops += len(lines)
            rec_splits[sp] = {"gt_entries": len(lines), "image_files": im_cnt}
            if len(lines) != im_cnt:
                rec_missing += abs(len(lines) - im_cnt)

    sha_dups = [v for v in sha_map.values() if len(v) > 1]
    return {
        "name": "vintext",
        "path": str(base.relative_to(ROOT)).replace("\\", "/"),
        "size_mb": dir_size_mb(base),
        "total_images": total_images,
        "total_text_instances": total_instances,
        "masked_unreadable_instances": masked_instances,
        "detection_splits": splits,
        "recognition_total_crops": rec_crops,
        "recognition_splits": rec_splits,
        "recognition_mismatch": rec_missing,
        "bad_images": bad_images,
        "bad_annotations": bad_annotations,
        "sha256_duplicate_groups": len(sha_dups),
    }


def audit_hc_recognition(base: Path) -> Dict[str, Any]:
    mrz_imgs = sorted((base / "images").glob("*.png")) if (base / "images").exists() else []
    mrz_lines_imgs = sorted((base / "images_lines").glob("*.png")) if (base / "images_lines").exists() else []
    vn_crops = list((base / "vietnamese_fields").rglob("*.jpg")) if (base / "vietnamese_fields").exists() else []
    intl_crops = list((base / "international_words").rglob("*.jpg")) if (base / "international_words").exists() else []
    all_imgs = mrz_imgs + mrz_lines_imgs + vn_crops + intl_crops
    with ThreadPoolExecutor(max_workers=8) as ex:
        bad_images = sum(1 for ok in ex.map(lambda p: verify_and_hash(p)[0], all_imgs) if not ok)

    gt_all = [ln for ln in (base / "gt_all.txt").read_text(encoding="utf-8").splitlines() if ln.strip()] if (base / "gt_all.txt").exists() else []
    vn_gt = [ln for ln in (base / "vietnamese_gt.txt").read_text(encoding="utf-8").splitlines() if ln.strip()] if (base / "vietnamese_gt.txt").exists() else []
    intl_gt = [ln for ln in (base / "international_gt.txt").read_text(encoding="utf-8").splitlines() if ln.strip()] if (base / "international_gt.txt").exists() else []
    mrz_gt = [ln for ln in (base / "gt.txt").read_text(encoding="utf-8").splitlines() if ln.strip()] if (base / "gt.txt").exists() else []

    missing_gt_files = 0
    for ln in gt_all:
        if "\t" not in ln or not (base / ln.split("\t", 1)[0]).exists():
            missing_gt_files += 1

    return {
        "name": "hc_recognition",
        "path": str(base.relative_to(ROOT)).replace("\\", "/"),
        "size_mb": dir_size_mb(base),
        "total_images": len(mrz_lines_imgs) + len(vn_crops) + len(intl_crops),
        "mrz_crop_images": len(mrz_imgs),
        "mrz_line_crop_images": len(mrz_lines_imgs),
        "mrz_gt_entries": len(mrz_gt),
        "vietnamese_field_crops": len(vn_crops),
        "vietnamese_gt_entries": len(vn_gt),
        "international_word_crops": len(intl_crops),
        "international_gt_entries": len(intl_gt),
        "gt_all_entries": len(gt_all),
        "missing_gt_files": missing_gt_files,
        "bad_images": bad_images,
        "bad_annotations": missing_gt_files,
    }


def audit_labeled_recognition(base: Path, name: str) -> Dict[str, Any]:
    gt_path = base / "gt.txt"
    if not gt_path.exists():
        return {"name": name, "status": "MISSING_GT"}

    splits: Dict[str, Any] = {}
    all_imgs: List[Path] = []
    bad_annotations = missing_files = 0
    total_entries = 0

    for sp in ["train", "val", "test"]:
        lbl_p = base / "labels" / f"{sp}.txt"
        im_dir = base / "images" / sp
        imgs = sorted(p for p in im_dir.iterdir() if p.is_file()) if im_dir.exists() else []
        all_imgs.extend(imgs)
        entries = [ln for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()] if lbl_p.exists() else []
        sp_bad = sp_miss = 0
        for ln in entries:
            total_entries += 1
            if "\t" not in ln:
                sp_bad += 1
                bad_annotations += 1
                continue
            rel, txt = ln.split("\t", 1)
            if not txt.strip() or "\t" in txt:
                sp_bad += 1
                bad_annotations += 1
            if not (base / rel).exists():
                sp_miss += 1
                missing_files += 1
        splits[sp] = {"images": len(imgs), "gt_entries": len(entries), "missing_files": sp_miss, "bad_annotations": sp_bad}

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda p: verify_and_hash(p), all_imgs))
    bad_images = sum(1 for ok, _, _ in results if not ok)
    sha_map: Dict[str, int] = {}
    for _, sha, _ in results:
        sha_map[sha] = sha_map.get(sha, 0) + 1
    sha_dups = sum(1 for c in sha_map.values() if c > 1)

    nr_count = 0
    nr_mf = base / "needs_review" / "manifest.jsonl"
    if nr_mf.exists():
        nr_count = sum(1 for ln in nr_mf.read_text(encoding="utf-8").splitlines() if ln.strip())

    return {
        "name": name,
        "path": str(base.relative_to(ROOT)).replace("\\", "/"),
        "size_mb": dir_size_mb(base),
        "total_images": len(all_imgs),
        "gt_entries": total_entries,
        "splits": splits,
        "needs_review_quarantined": nr_count,
        "bad_images": bad_images,
        "missing_files": missing_files,
        "bad_annotations": bad_annotations + missing_files,
        "sha256_duplicate_groups": sha_dups,
        "status": "AVAILABLE",
    }


def audit_e2e(base: Path) -> Dict[str, Any]:
    gt = base / "ground_truth.jsonl"
    if not gt.exists():
        return {"status": "SCHEMA_ONLY"}
    rows = [json.loads(l) for l in gt.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad_imgs = sum(1 for r in rows if not verify_and_hash(base / r["image_path"])[0])
    cls_cnt = Counter(r["document_class"] for r in rows)
    grp_cnt = Counter(r.get("doc_group", "unknown") for r in rows)
    return {
        "name": "end_to_end_evaluation",
        "path": str(base.relative_to(ROOT)).replace("\\", "/"),
        "size_mb": dir_size_mb(base),
        "total_samples": len(rows),
        "bad_images": bad_imgs,
        "doc_group_distribution": dict(sorted(grp_cnt.items())),
        "class_distribution": dict(sorted(cls_cnt.items())),
    }


def main() -> None:
    report: Dict[str, Any] = {"datasets": {}}
    checks = [
        ("cccd_detection", DATASETS / "cccd" / "detection", lambda p: audit_yolo_detection(p, "cccd_detection")),
        ("cccd_classification", DATASETS / "cccd" / "classification", lambda p: audit_imagefolder(p, "cccd_classification")),
        ("cccd_field_detection", DATASETS / "cccd" / "field_detection", lambda p: audit_yolo_detection(p, "cccd_field_detection")),
        ("cccd_recognition", DATASETS / "cccd" / "recognition", lambda p: audit_labeled_recognition(p, "cccd_recognition")),
        ("cccd_kie", DATASETS / "cccd" / "kie", lambda p: audit_kie_jsonl(p, "cccd_kie")),
        ("gplx_detection", DATASETS / "gplx" / "detection", lambda p: audit_yolo_detection(p, "gplx_detection")),
        ("gplx_field_detection", DATASETS / "gplx" / "field_detection", lambda p: audit_yolo_detection(p, "gplx_field_detection")),
        ("gplx_segmentation", DATASETS / "gplx" / "segmentation", lambda p: audit_yolo_pose_or_seg(p, "gplx_segmentation", "seg")),
        ("gplx_corner_detection", DATASETS / "gplx" / "corner_detection", lambda p: audit_yolo_pose_or_seg(p, "gplx_corner_detection", "pose")),
        ("gplx_recognition", DATASETS / "gplx" / "recognition", lambda p: audit_labeled_recognition(p, "gplx_recognition")),
        ("gplx_kie", DATASETS / "gplx" / "kie", lambda p: audit_kie_jsonl(p, "gplx_kie")),
        ("bhyt_detection", DATASETS / "bhyt" / "detection", lambda p: audit_yolo_detection(p, "bhyt_detection")),
        ("bhyt_field_detection", DATASETS / "bhyt" / "field_detection", lambda p: audit_yolo_detection(p, "bhyt_field_detection")),
        ("bhyt_segmentation", DATASETS / "bhyt" / "segmentation", lambda p: audit_yolo_pose_or_seg(p, "bhyt_segmentation", "seg")),
        ("bhyt_corner_detection", DATASETS / "bhyt" / "corner_detection", lambda p: audit_yolo_pose_or_seg(p, "bhyt_corner_detection", "pose")),
        ("bhyt_recognition", DATASETS / "bhyt" / "recognition", lambda p: audit_labeled_recognition(p, "bhyt_recognition")),
        ("bhyt_kie", DATASETS / "bhyt" / "kie", lambda p: audit_kie_jsonl(p, "bhyt_kie")),
        ("hc_detection", DATASETS / "hc" / "detection", lambda p: audit_yolo_detection(p, "hc_detection")),
        ("hc_classification", DATASETS / "hc" / "classification", lambda p: audit_imagefolder(p, "hc_classification")),
        ("hc_field_detection", DATASETS / "hc" / "field_detection", lambda p: audit_yolo_detection(p, "hc_field_detection")),
        ("hc_segmentation", DATASETS / "hc" / "segmentation", lambda p: audit_yolo_pose_or_seg(p, "hc_segmentation", "seg")),
        ("hc_corner_detection", DATASETS / "hc" / "corner_detection", lambda p: audit_yolo_pose_or_seg(p, "hc_corner_detection", "pose")),
        ("hc_recognition", DATASETS / "hc" / "recognition", audit_hc_recognition),
        ("hc_kie", DATASETS / "hc" / "kie", lambda p: audit_kie_jsonl(p, "hc_kie")),
        ("vintext", DATASETS / "shared" / "vintext", audit_vintext),
        ("midv500_segmentation", DATASETS / "shared" / "midv500" / "segmentation", lambda p: audit_yolo_pose_or_seg(p, "midv500_segmentation", "seg")),
        ("midv500_corner_detection", DATASETS / "shared" / "midv500" / "corner_detection", lambda p: audit_yolo_pose_or_seg(p, "midv500_corner_detection", "pose")),
        ("shared_foreign_id_seg", DATASETS / "shared" / "foreign_id_seg", lambda p: audit_yolo_pose_or_seg(p, "shared_foreign_id_seg", "seg")),
        ("shared_corner_detection", DATASETS / "shared" / "corner_detection", lambda p: audit_yolo_pose_or_seg(p, "shared_corner_detection", "pose")),
        ("shared_orientation", DATASETS / "shared" / "orientation", lambda p: audit_imagefolder(p, "shared_orientation")),
        ("synthetic_mockups_detection", DATASETS / "shared" / "synthetic_mockups" / "detection", lambda p: audit_yolo_detection(p, "synthetic_mockups_detection")),
        ("synthetic_mockups_segmentation", DATASETS / "shared" / "synthetic_mockups" / "segmentation", lambda p: audit_yolo_pose_or_seg(p, "synthetic_mockups_segmentation", "seg")),
        ("synthetic_mockups_corner_detection", DATASETS / "shared" / "synthetic_mockups" / "corner_detection", lambda p: audit_yolo_pose_or_seg(p, "synthetic_mockups_corner_detection", "pose")),
        ("synthetic_mockups_kie", DATASETS / "shared" / "synthetic_mockups" / "kie", lambda p: audit_kie_jsonl(p, "synthetic_mockups_kie")),
        ("end_to_end", DATASETS / "evaluation" / "end_to_end", audit_e2e),
    ]
    for key, path, fn in checks:
        if path.exists() and (not key.endswith(("detection", "segmentation", "corner_detection")) or (path / "data.yaml").exists()):
            print(f"Auditing {key}...", flush=True)
            report["datasets"][key] = fn(path)
        else:
            print(f"Skipping missing {key} at {path}", flush=True)

    for stat_name in ["cccd_dedup_stats", "cccd_back_front_stats", "gplx_dedup_stats", "bhyt_dedup_stats"]:
        st_file = DATASETS / "metadata" / f"{stat_name}.json"
        if st_file.exists():
            report[stat_name] = json.loads(st_file.read_text(encoding="utf-8"))

    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Audit written to {AUDIT_PATH}", flush=True)


if __name__ == "__main__":
    main()
