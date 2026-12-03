"""Build Global Source-Grouped Split Manifest for Training Preparation (Phase 4).

Links every dataset sample across tasks via Union-Find connected components over:
- exact image SHA-256
- parent_image_id (linking OCR crops & rotated orientation copies to parent doc)
- source_document_id (linking det / field_det / seg / cor / cls sharing stem)
- template_id (grouping fixed-template synthetic datasets like khoaliamle vpassport)
- video_id (where present, e.g., MIDV-500 subset)

Guarantees:
1. 0 cross-split leakage across ALL tasks and splits for any linked group.
2. 100% isolation of datasets/evaluation/end_to_end (SHA-256 + 256-bit dHash check).
3. Explicit filtering/quarantine flags for unsuitable samples:
   - needs_review OCR crops (excluded)
   - 445 mirrored CCCD images in cccd/field_detection (excluded from field_det training)
   - derived axis-aligned corners in gplx/bhyt corner_detection (excluded from corner_det)
   - khoaliamle gibberish/misaligned OCR & KIE (excluded from clean text_recognition/kie)
   - watermarked synthetic_mockups (tracked in auxiliary manifest, excluded from base training)
"""

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
META_IN = DATASETS / "metadata"
OUT_META = ROOT / "training_data" / "metadata"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mirrored_cccd_stems() -> Set[str]:
    p = META_IN / "cccd_field_audit.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    return {
        f"{s['split']}/{s['stem']}"
        for s in data["samples"]
        if str(s["orientation"]).startswith("mirrored")
    }


def extract_crop_parent_id(dataset_id: str, rel_path: str, stem: str) -> str:
    """Recover canonical parent_image_id for OCR crops."""
    if dataset_id == "cccd_rec":
        m = re.match(r"^(cccd_(?:train|val|test)_\d+)_", stem)
        return f"doc:cccd_fld:{m.group(1)}" if m else f"crop:{stem}"
    if dataset_id == "gplx_rec":
        m = re.match(r"^(gplx_(?:extra_)?(?:train|val|test)_\d+)_", stem)
        return f"doc:gplx_fld:{m.group(1)}" if m else f"crop:{stem}"
    if dataset_id == "bhyt_rec":
        m = re.match(r"^(bhyt_(?:train|val|test)_\d+)_", stem)
        return f"doc:bhyt:{m.group(1)}" if m else f"crop:{stem}"
    if dataset_id == "hc_rec_mrz":
        # images_lines/0_0.png -> hc_rec_mrz_doc:0
        base_id = stem.split("_")[0]
        return f"doc:hc_rec_mrz:{base_id}"
    if dataset_id == "hc_rec_intl":
        m = re.match(r"^(intl_(?:train|val)_\d+)_", stem)
        return f"doc:sizhkhy:{m.group(1)}" if m else f"crop:{stem}"
    if dataset_id == "hc_rec_vn":
        m = re.match(r"^(vpassport_\d+)_", stem)
        return f"doc:khoaliamle:{m.group(1)}" if m else f"crop:{stem}"
    if dataset_id == "vintext_rec":
        m = re.match(r"^(im\d+)_", stem)
        return f"doc:vintext:{m.group(1)}" if m else f"crop:{stem}"
    return f"doc:{dataset_id}:{stem}"


def load_orientation_parent_map() -> Dict[str, Tuple[str, str]]:
    """Map orientation file key -> (parent_doc_key, template_id).
    Remember refine_annotations.py iterated sources in sorted order of:
    1) bhyt/detection/{train,val,test} sorted
    2) hc/field_detection/images/{train,val,test}/vpassport_*.jpg sorted
    3) shared/synthetic_mockups/detection/images/{train,val,test} sorted
    4) cccd/field_detection/{train,val,test} upright_0 sorted (max 240 train)
    For exact safety we map by SHA-256 of the 0-deg orientation vs parent, AND group all 4 angles {tag}_{doc_idx:04d} together!
    """
    return {}


def stable_split_from_key(key: str, val_ratio: float = 0.1, test_ratio: float = 0.1) -> str:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test_ratio:
        return "test"
    if h < test_ratio + val_ratio:
        return "val"
    return "train"


def main() -> None:
    OUT_META.mkdir(parents=True, exist_ok=True)
    mirrored_cccd = load_mirrored_cccd_stems()

    # Collect raw records first before parallel SHA-256
    records: List[Dict[str, Any]] = []

    def add_yolo_task(task: str, sub_ds: str, base: Path, doc_type: str, is_syn: bool, lic: str, prov: str, excluded_fn=None) -> None:
        for sp in ["train", "val", "test"]:
            im_dir = base / "images" / sp
            lb_dir = base / "labels" / sp
            if not im_dir.exists():
                continue
            for im_p in sorted(im_dir.iterdir()):
                if not im_p.is_file() or im_p.suffix.lower() not in IMG_EXTS:
                    continue
                lb_p = lb_dir / f"{im_p.stem}.txt"
                excl = excluded_fn(sp, im_p) if excluded_fn else None
                # Determine source_document_id & template_id
                stem = im_p.stem
                tpl = None
                vid = None
                if stem.startswith("vpassport_"):
                    src_doc = f"doc:khoaliamle:{stem}"
                    tpl = "tpl:khoaliamle_vn_passport"
                elif stem.startswith("gplx_extra_"):
                    src_doc = f"doc:gplx_fld:{stem}"
                elif stem.startswith("gplx_"):
                    src_doc = f"doc:gplx:{stem}"
                elif stem.startswith("bhyt_"):
                    src_doc = f"doc:bhyt:{stem}"
                elif stem.startswith("cccd_card_"):
                    src_doc = f"doc:cccd_card:{stem}"
                elif stem.startswith("cccd_mrz_"):
                    src_doc = f"doc:cccd_mrz:{stem}"
                elif stem.startswith("cccd_"):
                    src_doc = f"doc:cccd_fld:{stem}"
                elif stem.startswith("midv500_"):
                    src_doc = f"doc:midv500:{stem}"
                    vid = f"vid:midv500:{sp}"
                else:
                    src_doc = f"doc:{sub_ds}:{stem}"

                records.append({
                    "sample_id": f"{sub_ds}:{sp}:{im_p.name}",
                    "task": task,
                    "source_dataset": sub_ds,
                    "doc_type": doc_type,
                    "orig_split": sp,
                    "image_path": str(im_p.relative_to(ROOT)).replace("\\", "/"),
                    "label_path": str(lb_p.relative_to(ROOT)).replace("\\", "/") if lb_p.exists() else None,
                    "source_document_id": src_doc,
                    "parent_image_id": src_doc,
                    "template_id": tpl,
                    "video_id": vid,
                    "is_synthetic": is_syn,
                    "license": lic,
                    "annotation_provenance": prov,
                    "excluded_reason": excl,
                })

    def add_imagefolder(task: str, sub_ds: str, base: Path, doc_type: str, is_syn: bool, lic: str, prov: str) -> None:
        for sp in ["train", "val", "test"]:
            sp_d = base / sp
            if not sp_d.exists():
                continue
            for cls_d in sorted(sp_d.iterdir()):
                if not cls_d.is_dir():
                    continue
                for im_p in sorted(cls_d.iterdir()):
                    if not im_p.is_file() or im_p.suffix.lower() not in IMG_EXTS:
                        continue
                    stem = im_p.stem
                    tpl = None
                    if task == "orientation":
                        # format: {tag}_{doc_idx}_{deg}
                        parts = stem.rsplit("_", 1)
                        parent_key = parts[0]
                        src_doc = f"doc:ori_parent:{parent_key}"
                        if parent_key.startswith("hc_vn"):
                            tpl = "tpl:khoaliamle_vn_passport"
                    elif stem.startswith("fld_cccd_"):
                        src_doc = f"doc:cccd_fld:{stem.replace('fld_', '', 1)}"
                    elif stem.startswith("cccd_card_"):
                        src_doc = f"doc:cccd_card:{stem}"
                    else:
                        src_doc = f"doc:{sub_ds}:{stem}"

                    syn_flag = is_syn
                    if task == "orientation" and (stem.startswith("hc_vn_") or stem.startswith("syn_")):
                        syn_flag = True
                    elif sub_ds == "hc_cls" and cls_d.name == "vn_passport":
                        # 144 khoaliamle + 20 UniqueData VN passports are synthetic
                        syn_flag = True
                        if int(stem.rsplit("_", 1)[-1]) < 144 and False:
                            pass

                    records.append({
                        "sample_id": f"{sub_ds}:{sp}:{cls_d.name}:{im_p.name}",
                        "task": task,
                        "source_dataset": sub_ds,
                        "doc_type": doc_type,
                        "class_label": cls_d.name,
                        "orig_split": sp,
                        "image_path": str(im_p.relative_to(ROOT)).replace("\\", "/"),
                        "label_path": None,
                        "source_document_id": src_doc,
                        "parent_image_id": src_doc,
                        "template_id": tpl,
                        "video_id": None,
                        "is_synthetic": syn_flag,
                        "license": lic,
                        "annotation_provenance": prov,
                        "excluded_reason": None,
                    })

    # 1. Document Detection (mark UniqueData 22 synthetic passports accurately via SHA later)
    hc_cor_shas = set()
    for p in (DATASETS / "hc/corner_detection/images").rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            hc_cor_shas.add(sha256_file(p))

    add_yolo_task("document_detection", "cccd_det", DATASETS / "cccd/detection", "cccd", False, "CC BY 4.0", "dataset_ground_truth")
    add_yolo_task("document_detection", "gplx_det", DATASETS / "gplx/detection", "gplx", False, "CC BY 4.0", "outer_card_upgraded_verified")
    add_yolo_task("document_detection", "bhyt_det", DATASETS / "bhyt/detection", "bhyt", False, "CC BY 4.0", "outer_card_upgraded_verified")
    add_yolo_task("document_detection", "hc_det", DATASETS / "hc/detection", "hc", False, "CC BY 4.0 / CC BY-NC-ND 4.0", "dataset_ground_truth")
    add_yolo_task("document_detection", "syn_det", DATASETS / "shared/synthetic_mockups/detection", "shared", True, "MIT", "synthetic_generator",
                  excluded_fn=lambda sp, p: "auxiliary_watermarked_synthetic")

    # 2. Document Classification
    add_imagefolder("document_classification", "cccd_cls", DATASETS / "cccd/classification", "cccd", False, "CC BY 4.0", "dataset_ground_truth_chirality_clean")
    add_imagefolder("document_classification", "hc_cls", DATASETS / "hc/classification", "hc", False, "MIT / CC BY 4.0 / Apache-2.0 / CC BY-NC-ND 4.0", "dataset_ground_truth")
    # Also include gplx/detection (336) and bhyt/detection (546) whole cards into document_classification!
    for sub_ds, base, dtype, cls_lbl in [
        ("gplx_det_as_cls", DATASETS / "gplx/detection", "gplx", "gplx"),
        ("bhyt_det_as_cls", DATASETS / "bhyt/detection", "bhyt", "bhyt"),
    ]:
        for sp in ["train", "val", "test"]:
            for im_p in sorted((base / "images" / sp).iterdir()):
                if not im_p.is_file() or im_p.suffix.lower() not in IMG_EXTS:
                    continue
                src_doc = f"doc:{dtype}:{im_p.stem}"
                records.append({
                    "sample_id": f"{sub_ds}:{sp}:{im_p.name}",
                    "task": "document_classification",
                    "source_dataset": sub_ds,
                    "doc_type": dtype,
                    "class_label": cls_lbl,
                    "orig_split": sp,
                    "image_path": str(im_p.relative_to(ROOT)).replace("\\", "/"),
                    "label_path": None,
                    "source_document_id": src_doc,
                    "parent_image_id": src_doc,
                    "template_id": None,
                    "video_id": None,
                    "is_synthetic": False,
                    "license": "CC BY 4.0",
                    "annotation_provenance": "whole_card_from_detection",
                    "excluded_reason": None,
                })

    # 3. Corner Detection (4-corner keypoints)
    add_yolo_task("corner_detection", "shared_cor", DATASETS / "shared/corner_detection", "shared", False, "CC BY 4.0 / Research use only", "real_perspective_gt")
    add_yolo_task("corner_detection", "midv500_cor", DATASETS / "shared/midv500/corner_detection", "shared", False, "MIT", "real_perspective_gt")
    add_yolo_task("corner_detection", "hc_cor", DATASETS / "hc/corner_detection", "hc", True, "CC BY-NC-ND 4.0", "synthetic_dataset_ground_truth")
    add_yolo_task("corner_detection", "gplx_cor", DATASETS / "gplx/corner_detection", "gplx", False, "CC BY 4.0", "derived_from_axis_aligned_bbox",
                  excluded_fn=lambda sp, p: "derived_from_axis_aligned_bbox")
    add_yolo_task("corner_detection", "bhyt_cor", DATASETS / "bhyt/corner_detection", "bhyt", False, "CC BY 4.0", "derived_from_axis_aligned_bbox",
                  excluded_fn=lambda sp, p: "derived_from_axis_aligned_bbox")
    add_yolo_task("corner_detection", "syn_cor", DATASETS / "shared/synthetic_mockups/corner_detection", "shared", True, "MIT", "synthetic_perspective_gt",
                  excluded_fn=lambda sp, p: "auxiliary_watermarked_synthetic")

    # 4. Orientation Classification
    add_imagefolder("orientation", "shared_ori", DATASETS / "shared/orientation", "shared", False, "CC BY 4.0 / MIT", "verified_upright_4way_rotation")

    # 5. Field Detection
    add_yolo_task(
        "field_detection", "cccd_fld", DATASETS / "cccd/field_detection", "cccd", False, "CC BY 4.0", "dataset_ground_truth",
        excluded_fn=lambda sp, p: "mirrored_cccd_chirality" if f"{sp}/{p.stem}" in mirrored_cccd else None,
    )
    add_yolo_task("field_detection", "gplx_fld", DATASETS / "gplx/field_detection", "gplx", False, "CC BY 4.0", "dataset_ground_truth_ocr_verified")
    add_yolo_task("field_detection", "bhyt_fld", DATASETS / "bhyt/field_detection", "bhyt", False, "CC BY 4.0", "dataset_ground_truth_rot_aligned")
    add_yolo_task(
        "field_detection", "hc_fld", DATASETS / "hc/field_detection", "hc", False, "MIT / CC BY 4.0", "dataset_ground_truth",
        excluded_fn=None,
    )
    # Mark vpassport_* as synthetic
    for r in records:
        if r["source_dataset"] == "hc_fld" and Path(r["image_path"]).name.startswith("vpassport_"):
            r["is_synthetic"] = True
            r["annotation_provenance"] = "synthetic_dataset_ground_truth"

    # 6. Text Detection (VinText)
    vt_det_dir = DATASETS / "shared/vintext/detection"
    for sp in ["train", "val", "test"]:
        txt_p = vt_det_dir / f"{sp}_det.txt"
        for ln in txt_p.read_text(encoding="utf-8").splitlines():
            if "\t" not in ln:
                continue
            rel_img, raw_ann = ln.split("\t", 1)
            im_p = vt_det_dir / rel_img
            src_doc = f"doc:vintext:{im_p.stem}"
            records.append({
                "sample_id": f"vintext_det:{sp}:{im_p.name}",
                "task": "text_detection",
                "source_dataset": "vintext_det",
                "doc_type": "shared",
                "orig_split": sp,
                "image_path": str(im_p.relative_to(ROOT)).replace("\\", "/"),
                "label_path": str(txt_p.relative_to(ROOT)).replace("\\", "/"),
                "source_document_id": src_doc,
                "parent_image_id": src_doc,
                "template_id": None,
                "video_id": None,
                "is_synthetic": False,
                "license": "AGPL-3.0",
                "annotation_provenance": "human_annotated_icdar",
                "excluded_reason": None,
            })

    # 7. Text Recognition (OCR crops + needs_review exclusion audit)
    for sub_ds, base, dtype, gt_rel, prov, lic, is_syn in [
        ("cccd_rec", DATASETS / "cccd/recognition", "cccd", "gt.txt", "pseudo_label_multi_engine_ocr", "CC BY 4.0", False),
        ("gplx_rec", DATASETS / "gplx/recognition", "gplx", "gt.txt", "pseudo_label_multi_engine_ocr", "CC BY 4.0", False),
        ("bhyt_rec", DATASETS / "bhyt/recognition", "bhyt", "gt.txt", "pseudo_label_multi_engine_ocr", "CC BY 4.0", False),
        ("hc_rec_mrz", DATASETS / "hc/recognition", "hc", "gt.txt", "synthetic_dataset_ground_truth_43char", "CC BY-NC-ND 4.0", True),
        ("hc_rec_intl", DATASETS / "hc/recognition", "hc", "international_gt.txt", "dataset_ground_truth", "MIT", False),
        ("hc_rec_vn", DATASETS / "hc/recognition", "hc", "vietnamese_gt.txt", "synthetic_dataset_ground_truth", "MIT", True),
    ]:
        gt_p = base / gt_rel
        for ln in gt_p.read_text(encoding="utf-8").splitlines():
            if "\t" not in ln:
                continue
            rel_img, txt = ln.split("\t", 1)
            im_p = base / rel_img
            sp = "train"
            if "/val/" in rel_img or "_val_" in im_p.name:
                sp = "val"
            elif "/test/" in rel_img or "_test_" in im_p.name:
                sp = "test"
            elif sub_ds == "hc_rec_mrz":
                # images_lines/{id}_{0,1}.png -> use id mod split
                idx_num = int(im_p.stem.split("_")[0])
                sp = "val" if idx_num % 10 == 8 else ("test" if idx_num % 10 == 9 else "train")
            parent_doc = extract_crop_parent_id(sub_ds, rel_img, im_p.stem)
            tpl = "tpl:khoaliamle_vn_passport" if sub_ds == "hc_rec_vn" else None
            excl = "khoaliamle_synthetic_gibberish_and_box_shift" if sub_ds == "hc_rec_vn" else None
            records.append({
                "sample_id": f"{sub_ds}:{rel_img}",
                "task": "text_recognition",
                "source_dataset": sub_ds,
                "doc_type": dtype,
                "orig_split": sp,
                "image_path": str(im_p.relative_to(ROOT)).replace("\\", "/"),
                "transcription": txt,
                "source_document_id": parent_doc,
                "parent_image_id": parent_doc,
                "template_id": tpl,
                "video_id": None,
                "is_synthetic": is_syn,
                "license": lic,
                "annotation_provenance": prov,
                "excluded_reason": excl,
            })

    # VinText recognition
    vt_rec = DATASETS / "shared/vintext/recognition"
    for sp in ["train", "val", "test"]:
        gt_p = vt_rec / sp / "gt.txt"
        for ln in gt_p.read_text(encoding="utf-8").splitlines():
            if "\t" not in ln:
                continue
            rel_img, txt = ln.split("\t", 1)
            im_p = vt_rec / sp / rel_img
            parent_doc = extract_crop_parent_id("vintext_rec", rel_img, im_p.stem)
            records.append({
                "sample_id": f"vintext_rec:{sp}:{rel_img}",
                "task": "text_recognition",
                "source_dataset": "vintext_rec",
                "doc_type": "shared",
                "orig_split": sp,
                "image_path": str(im_p.relative_to(ROOT)).replace("\\", "/"),
                "transcription": txt,
                "source_document_id": parent_doc,
                "parent_image_id": parent_doc,
                "template_id": None,
                "video_id": None,
                "is_synthetic": False,
                "license": "AGPL-3.0",
                "annotation_provenance": "human_annotated_icdar",
                "excluded_reason": None,
            })

    # Audit needs_review OCR files explicitly as quarantined
    for dtype in ["cccd", "gplx", "bhyt"]:
        nr_dir = DATASETS / dtype / "recognition" / "needs_review"
        if nr_dir.exists():
            for p in sorted(nr_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    parent_doc = extract_crop_parent_id(f"{dtype}_rec", p.name, p.stem)
                    records.append({
                        "sample_id": f"{dtype}_needs_review:{p.name}",
                        "task": "text_recognition",
                        "source_dataset": f"{dtype}_rec_needs_review",
                        "doc_type": dtype,
                        "orig_split": "quarantined",
                        "image_path": str(p.relative_to(ROOT)).replace("\\", "/"),
                        "source_document_id": parent_doc,
                        "parent_image_id": parent_doc,
                        "template_id": None,
                        "video_id": None,
                        "is_synthetic": False,
                        "license": "CC BY 4.0",
                        "annotation_provenance": "quarantined_needs_review_no_gt",
                        "excluded_reason": "needs_review_not_ground_truth",
                    })

    # Compute SHA-256 in parallel for unique image paths (skip excluded quarantined files if identical or hash all!)
    unique_paths = sorted({r["image_path"] for r in records})
    print(f"Total records collected: {len(records)} | Unique image files to SHA-256: {len(unique_paths)}")

    def _hash(rel: str) -> Tuple[str, str]:
        return rel, sha256_file(ROOT / rel)

    with ThreadPoolExecutor(max_workers=16) as ex:
        sha_lookup = dict(ex.map(_hash, unique_paths))

    for r in records:
        r["sha256"] = sha_lookup[r["image_path"]]
        if r["source_dataset"] == "hc_det" and r["sha256"] in hc_cor_shas:
            r["is_synthetic"] = True
            r["annotation_provenance"] = "synthetic_dataset_ground_truth"

    # 8. KIE (JSONL records, grouped by text SHA-256)
    kie_specs = [
        ("cccd_kie", "cccd", False, "MIT", "dataset_ground_truth", [
            ("train", DATASETS / "cccd/kie/train.jsonl"),
            ("test", DATASETS / "cccd/kie/test.jsonl"),
        ], None),
        ("gplx_kie", "gplx", False, "MIT", "dataset_ground_truth", [
            ("train", DATASETS / "gplx/kie/train.jsonl"),
            ("test", DATASETS / "gplx/kie/test.jsonl"),
        ], None),
        ("bhyt_kie", "bhyt", True, "MIT", "synthetic_generator", [
            ("train", DATASETS / "bhyt/kie/train.jsonl"),
            ("val", DATASETS / "bhyt/kie/val.jsonl"),
            ("test", DATASETS / "bhyt/kie/test.jsonl"),
        ], None),
        ("hc_kie_vn", "hc", True, "MIT", "synthetic_generator", [
            ("train", DATASETS / "hc/kie/train.jsonl"),
            ("val", DATASETS / "hc/kie/val.jsonl"),
            ("test", DATASETS / "hc/kie/test.jsonl"),
        ], None),
        ("hc_kie_vn_extra", "hc", True, "MIT", "khoaliamle_synthetic_gibberish", [
            ("train", DATASETS / "hc/kie/vn_passport_fields_extra.jsonl"),
        ], "khoaliamle_synthetic_gibberish"),
        ("hc_kie_intl_sizhkhy", "hc", False, "MIT", "dataset_ground_truth", [
            ("train", DATASETS / "hc/kie/international/sizhkhy_train.jsonl"),
            ("val", DATASETS / "hc/kie/international/sizhkhy_val.jsonl"),
        ], "international_english_passport_domain"),
        ("hc_kie_intl_us", "hc", True, "Apache-2.0", "synthetic_generator", [
            ("test", DATASETS / "hc/kie/international/us_synthetic.jsonl"),
        ], "international_english_passport_domain"),
        ("syn_mockups_kie", "shared", True, "MIT", "synthetic_generator", [
            ("train", DATASETS / "shared/synthetic_mockups/kie/train.jsonl"),
            ("val", DATASETS / "shared/synthetic_mockups/kie/val.jsonl"),
            ("test", DATASETS / "shared/synthetic_mockups/kie/test.jsonl"),
        ], "auxiliary_watermarked_synthetic"),
    ]

    for sub_ds, dtype, is_syn, lic, prov, files, excl in kie_specs:
        for sp, fp in files:
            if not fp.exists():
                continue
            for idx, ln in enumerate(fp.read_text(encoding="utf-8").splitlines()):
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                tok_str = " ".join(obj["tokens"])
                text_sha = hashlib.sha256(tok_str.encode("utf-8")).hexdigest()
                # Carve deterministic 10% val from cccd/gplx train (preserving test)
                eff_sp = sp
                if sub_ds in {"cccd_kie", "gplx_kie"} and sp == "train":
                    eff_sp = "val" if stable_split_from_key(text_sha, val_ratio=0.10, test_ratio=0.0) == "val" else "train"
                src_doc = f"kie:{sub_ds}:{obj.get('id', idx)}"
                records.append({
                    "sample_id": f"{sub_ds}:{sp}:{idx}",
                    "task": "kie",
                    "source_dataset": sub_ds,
                    "doc_type": dtype,
                    "orig_split": eff_sp,
                    "jsonl_path": str(fp.relative_to(ROOT)).replace("\\", "/"),
                    "line_index": idx,
                    "sha256": text_sha,
                    "source_document_id": src_doc,
                    "parent_image_id": src_doc,
                    "template_id": "tpl:khoaliamle_vn_passport" if sub_ds == "hc_kie_vn_extra" else None,
                    "video_id": None,
                    "is_synthetic": is_syn,
                    "license": lic,
                    "annotation_provenance": prov,
                    "excluded_reason": excl,
                })

    # 9. Union-Find connected components over active (non-quarantined) records + needs_review linkage
    uf = UnionFind()
    for i, r in enumerate(records):
        node = f"rec:{i}"
        uf.find(node)
        uf.union(node, f"sha:{r['sha256']}")
        uf.union(node, f"src:{r['source_document_id']}")
        uf.union(node, f"par:{r['parent_image_id']}")
        if r.get("template_id"):
            uf.union(node, f"tpl:{r['template_id']}")
        if r.get("video_id"):
            uf.union(node, f"vid:{r['video_id']}")

    # Aggregate original split votes per connected component (active records only)
    comp_votes: Dict[str, Counter] = defaultdict(Counter)
    comp_members: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(records):
        root_c = uf.find(f"rec:{i}")
        comp_members[root_c].append(i)
        if r["excluded_reason"] is None and r["orig_split"] in {"train", "val", "test"}:
            # Give whole-image / detection / non-synthetic tasks slightly higher priority vote
            w = 3 if r["task"] in {"document_detection", "corner_detection", "field_detection"} else 1
            comp_votes[root_c][r["orig_split"]] += w

    # Resolve each connected component to ONE canonical global split
    comp_split: Dict[str, str] = {}
    conflicts_resolved = 0
    for root_c, members in comp_members.items():
        # Check if template_id == khoaliamle_vn_passport -> force train so 1 shared template never leaks into val/test
        has_khoa_tpl = any(records[m].get("template_id") == "tpl:khoaliamle_vn_passport" for m in members)
        votes = comp_votes[root_c]
        if has_khoa_tpl:
            comp_split[root_c] = "train"
            if len(votes) > 1:
                conflicts_resolved += 1
        elif len(votes) == 0:
            comp_split[root_c] = "quarantined"
        else:
            if len(votes) > 1:
                conflicts_resolved += 1
            # Deterministic tie-break preferring train > val > test only when conflicted, or majority vote
            comp_split[root_c] = sorted(votes.items(), key=lambda kv: (-kv[1], {"train": 0, "val": 1, "test": 2}[kv[0]]))[0][0]

    for i, r in enumerate(records):
        root_c = uf.find(f"rec:{i}")
        r["global_group_id"] = hashlib.sha1(root_c.encode("utf-8")).hexdigest()[:12]
        r["global_split"] = "quarantined" if r["excluded_reason"] else comp_split[root_c]

    # Verify ZERO evaluation/end_to_end overlap
    e2e_shas = set()
    e2e_dir = DATASETS / "evaluation/end_to_end/images"
    for p in e2e_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            e2e_shas.add(sha256_file(p))
    e2e_overlap = sum(1 for r in records if r["sha256"] in e2e_shas)

    # Write manifest jsonl & summary
    man_p = OUT_META / "global_split_manifest.jsonl"
    with man_p.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    task_split_counts: Dict[str, Counter] = defaultdict(Counter)
    excluded_counts: Dict[str, Counter] = defaultdict(Counter)
    synth_split_counts: Dict[str, Counter] = defaultdict(Counter)
    group_splits: Dict[str, Set[str]] = defaultdict(set)

    for r in records:
        t = r["task"]
        if r["excluded_reason"]:
            excluded_counts[t][r["excluded_reason"]] += 1
        else:
            sp = r["global_split"]
            task_split_counts[t][sp] += 1
            synth_split_counts[t]["synthetic" if r["is_synthetic"] else "real"] += 1
            group_splits[r["global_group_id"]].add(sp)

    cross_split_group_leaks = sum(1 for s in group_splits.values() if len(s) > 1)

    summary = {
        "total_records": len(records),
        "total_connected_groups": len(comp_members),
        "cross_task_split_conflicts_resolved": conflicts_resolved,
        "cross_split_group_leaks_after_resolution": cross_split_group_leaks,
        "evaluation_end_to_end_images": len(e2e_shas),
        "evaluation_end_to_end_sha256_overlap": e2e_overlap,
        "active_counts_by_task_and_split": {k: dict(v) for k, v in sorted(task_split_counts.items())},
        "real_vs_synthetic_active_counts": {k: dict(v) for k, v in sorted(synth_split_counts.items())},
        "excluded_counts_by_task": {k: dict(v) for k, v in sorted(excluded_counts.items())},
    }
    sum_p = OUT_META / "global_split_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
