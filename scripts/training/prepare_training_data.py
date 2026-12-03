"""Assemble unified training_data/ workspace using OS hardlinks & canonical manifests.

Reads training_data/metadata/global_split_manifest.jsonl and materializes:
  1. training_data/document_detection/
  2. training_data/document_classification/
  3. training_data/corner_detection/
  4. training_data/orientation/
  5. training_data/field_detection/
  6. training_data/text_detection/
  7. training_data/text_recognition/
  8. training_data/kie/
  9. training_data/metadata/training_data_summary.json

Idempotent: clears and rebuilds lightweight label/manifest/hardlink trees cleanly
without ever touching or modifying datasets/ source files.
"""

import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
TDATA = ROOT / "training_data"
META = TDATA / "metadata"

# ---------------------------------------------------------------------------
# Canonical Class Schemas & Remapping Tables
# ---------------------------------------------------------------------------
DOC_DET_NAMES = ["cccd_front", "cccd_back", "gplx", "bhyt", "passport_info_page"]
DOC_DET_REMAP = {
    "cccd_det": {0: 0, 1: 1},
    "gplx_det": {0: 2},
    "bhyt_det": {0: 3},
    "hc_det": {0: 4},
}

FIELD_CANONICAL = [
    "id",
    "name",
    "dob",
    "gender",
    "nationality",
    "origin_place1",
    "origin_place2",
    "current_place1",
    "current_place2",
    "address",
    "issue_date",
    "expire_date",
    "issue_place",
    "mrz",
    "id_back",
    "personal_identifi",
    "license_level",
    "issue_day",
    "issue_month",
    "issue_year",
    "initial_hospital",
    "pob",
    "cmnd",
    "nameid",
    "cccd_title",
    "gplx_title",
    "bhyt_title",
]
FIELD_IDX = {n: i for i, n in enumerate(FIELD_CANONICAL)}

# Raw source class name -> canonical class name
FIELD_NAME_MAP = {
    "cccd_fld": {
        "current_place1": "current_place1",
        "current_place2": "current_place2",
        "dob": "dob",
        "expire_date": "expire_date",
        "gender": "gender",
        "id": "id",
        "id_": "id_back",
        "issue_date": "issue_date",
        "name": "name",
        "nationality": "nationality",
        "origin_place1": "origin_place1",
        "origin_place2": "origin_place2",
        "personal_identifi": "personal_identifi",
        "cccd_title": "cccd_title",
        "mrz": "mrz",
    },
    "gplx_fld": {
        "dob": "dob",
        "expire_date": "expire_date",
        "id": "id",
        "iday": "issue_day",
        "imonth": "issue_month",
        "iplace": "issue_place",
        "iyear": "issue_year",
        "level": "license_level",
        "name": "name",
        "nationality": "nationality",
        "origin_place1": "origin_place1",
        "origin_place2": "origin_place2",
        "address": "address",
        "issue_date": "issue_date",
        "gplx_title": "gplx_title",
    },
    "bhyt_fld": {
        "dob": "dob",
        "expire_date": "expire_date",
        "gender": "gender",
        "id": "id",
        "ihos": "initial_hospital",
        "iplace": "issue_place",
        "issue_date": "issue_date",
        "name": "name",
        "bhyt_title": "bhyt_title",
    },
    "hc_fld": {
        "fullname": "name",
        "nationality": "nationality",
        "pob": "pob",
        "dob": "dob",
        "sex": "gender",
        "cmnd": "cmnd",
        "passportid": "id",
        "nameid": "nameid",
        "passportid2": "id",
        "mrz": "mrz",
    },
}

KIE_ENTITIES = [
    "id_number",
    "full_name",
    "date_of_birth",
    "gender",
    "nationality",
    "place_of_origin",
    "place_of_residence",
    "issue_date",
    "expiry_date",
    "issue_place",
    "license_class",
    "initial_hospital",
    "valid_from",
    "five_years_date",
    "mrz",
]
KIE_ENTITY_ALIAS = {
    "address": "place_of_residence",
    "date_of_expiry": "expiry_date",
    "date_of_issue": "issue_date",
    "sex": "gender",
    "class": "license_class",
}


def hardlink_or_copy(src: Path, dst: Path) -> bool:
    """Create OS hardlink when possible; return True if hardlinked, False if copied."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            s1, s2 = os.stat(src), os.stat(dst)
            if s1.st_ino == s2.st_ino and s1.st_dev == s2.st_dev:
                return True
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
        return True
    except OSError:
        shutil.copy2(src, dst)
        return False


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def remap_kie_tags(raw_tags: List[str]) -> List[str]:
    out = []
    prev_ent = None
    for t in raw_tags:
        if t == "O" or "-" not in t:
            out.append("O")
            prev_ent = None
            continue
        pref, ent = t.split("-", 1)
        ent = KIE_ENTITY_ALIAS.get(ent, ent)
        if ent not in KIE_ENTITIES:
            out.append("O")
            prev_ent = None
            continue
        if pref == "I" and prev_ent != ent:
            pref = "B"
        out.append(f"{pref}-{ent}")
        prev_ent = ent
    return out


def build_all() -> None:
    manifest_path = META / "global_split_manifest.jsonl"
    assert manifest_path.exists(), f"Missing {manifest_path}. Run build_global_splits.py first."

    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with manifest_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                by_task[r["task"]].append(r)

    # Cache source YAML names for field_detection
    src_field_names: Dict[str, List[str]] = {}
    for s_key, rel in [
        ("cccd_fld", "cccd/field_detection/data.yaml"),
        ("gplx_fld", "gplx/field_detection/data.yaml"),
        ("bhyt_fld", "bhyt/field_detection/data.yaml"),
        ("hc_fld", "hc/field_detection/data.yaml"),
    ]:
        src_field_names[s_key] = yaml.safe_load((DATASETS / rel).read_text(encoding="utf-8"))["names"]

    summary: Dict[str, Any] = {"tasks": {}, "hardlink_stats": {"linked": 0, "copied": 0}}

    def track_link(src: Path, dst: Path) -> None:
        if hardlink_or_copy(src, dst):
            summary["hardlink_stats"]["linked"] += 1
        else:
            summary["hardlink_stats"]["copied"] += 1

    # -----------------------------------------------------------------------
    # 1. DOCUMENT DETECTION (YOLOv8)
    # -----------------------------------------------------------------------
    out_d = TDATA / "document_detection"
    reset_dir(out_d)
    for sp in ["train", "val", "test"]:
        (out_d / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_d / "labels" / sp).mkdir(parents=True, exist_ok=True)

    active, excluded = [], []
    cls_counts = Counter()
    sp_counts = Counter()
    for r in by_task["document_detection"]:
        if r["excluded_reason"]:
            excluded.append(r)
            continue
        sp = r["global_split"]
        src_im = ROOT / r["image_path"]
        src_lb = ROOT / r["label_path"]
        out_name = f"{r['source_dataset']}_{r['orig_split']}_{src_im.stem}{src_im.suffix.lower()}"
        dst_im = out_d / "images" / sp / out_name
        dst_lb = out_d / "labels" / sp / f"{Path(out_name).stem}.txt"

        remap = DOC_DET_REMAP[r["source_dataset"]]
        new_lines = []
        for ln in src_lb.read_text(encoding="utf-8").splitlines():
            p = ln.strip().split()
            if len(p) != 5:
                continue
            cid = int(p[0])
            if cid not in remap:
                continue
            ncid = remap[cid]
            xc, yc, bw, bh = [max(0.0, min(1.0, float(v))) for v in p[1:5]]
            if bw <= 1e-4 or bh <= 1e-4:
                continue
            new_lines.append(f"{ncid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            cls_counts[DOC_DET_NAMES[ncid]] += 1
        if not new_lines:
            excluded.append({**r, "excluded_reason": "empty_after_remap"})
            continue
        track_link(src_im, dst_im)
        dst_lb.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        sp_counts[sp] += 1
        active.append({**r, "td_image": str(dst_im.relative_to(ROOT)).replace("\\", "/")})

    (out_d / "data.yaml").write_text(
        yaml.safe_dump({
            "path": "training_data/document_detection",
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(DOC_DET_NAMES),
            "names": DOC_DET_NAMES,
        }, sort_keys=False),
        encoding="utf-8",
    )
    write_jsonl(out_d / "manifest.jsonl", active)
    write_jsonl(out_d / "excluded_samples.jsonl", excluded)
    (out_d / "class_distribution.json").write_text(json.dumps({"splits": dict(sp_counts), "classes": dict(cls_counts)}, indent=2), encoding="utf-8")
    summary["tasks"]["document_detection"] = {"splits": dict(sp_counts), "classes": dict(cls_counts), "excluded": len(excluded)}

    # -----------------------------------------------------------------------
    # 2. DOCUMENT CLASSIFICATION (ImageFolder)
    # -----------------------------------------------------------------------
    out_d = TDATA / "document_classification"
    reset_dir(out_d)
    cls_names = ["cccd_front", "cccd_back", "gplx", "bhyt", "vn_passport", "intl_passport"]
    active, excluded = [], []
    cls_counts, sp_counts = Counter(), Counter()
    seen_sha_cls = set()
    for r in by_task["document_classification"]:
        if r["excluded_reason"]:
            excluded.append(r)
            continue
        sp = r["global_split"]
        lbl = r["class_label"]
        key = (sp, lbl, r["sha256"])
        if key in seen_sha_cls:
            excluded.append({**r, "excluded_reason": "duplicate_sha_in_same_split_class"})
            continue
        seen_sha_cls.add(key)
        src_im = ROOT / r["image_path"]
        out_name = f"{r['source_dataset']}_{r['orig_split']}_{src_im.stem}{src_im.suffix.lower()}"
        dst_im = out_d / sp / lbl / out_name
        track_link(src_im, dst_im)
        sp_counts[sp] += 1
        cls_counts[lbl] += 1
        active.append({**r, "td_image": str(dst_im.relative_to(ROOT)).replace("\\", "/")})

    write_jsonl(out_d / "manifest.jsonl", active)
    write_jsonl(out_d / "excluded_samples.jsonl", excluded)
    (out_d / "class_distribution.json").write_text(json.dumps({"splits": dict(sp_counts), "classes": dict(cls_counts), "classes_ordered": cls_names}, indent=2), encoding="utf-8")
    summary["tasks"]["document_classification"] = {"splits": dict(sp_counts), "classes": dict(cls_counts), "excluded": len(excluded)}

    # -----------------------------------------------------------------------
    # 3. CORNER DETECTION (YOLOv8-Pose, genuine perspective GT only)
    # -----------------------------------------------------------------------
    out_d = TDATA / "corner_detection"
    reset_dir(out_d)
    for sp in ["train", "val", "test"]:
        (out_d / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_d / "labels" / sp).mkdir(parents=True, exist_ok=True)
    active, excluded = [], []
    sp_counts = Counter()
    prov_counts = Counter()
    for r in by_task["corner_detection"]:
        if r["excluded_reason"]:
            excluded.append(r)
            continue
        sp = r["global_split"]
        src_im = ROOT / r["image_path"]
        src_lb = ROOT / r["label_path"]
        new_lines = []
        for ln in src_lb.read_text(encoding="utf-8").splitlines():
            p = ln.strip().split()
            if len(p) != 17:
                continue
            vals = [float(v) for v in p[1:]]
            xc, yc, bw, bh = [max(0.0, min(1.0, v)) for v in vals[:4]]
            if bw <= 1e-4 or bh <= 1e-4:
                continue
            kpts = []
            for i in range(4):
                kx = max(0.0, min(1.0, vals[4 + 3 * i]))
                ky = max(0.0, min(1.0, vals[5 + 3 * i]))
                vis = int(vals[6 + 3 * i]) if vals[6 + 3 * i] >= 0 else 2
                kpts.append(f"{kx:.6f} {ky:.6f} {vis}")
            new_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} " + " ".join(kpts))
        if not new_lines:
            excluded.append({**r, "excluded_reason": "invalid_pose_label"})
            continue
        out_name = f"{r['source_dataset']}_{r['orig_split']}_{src_im.stem}{src_im.suffix.lower()}"
        dst_im = out_d / "images" / sp / out_name
        dst_lb = out_d / "labels" / sp / f"{Path(out_name).stem}.txt"
        track_link(src_im, dst_im)
        dst_lb.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        sp_counts[sp] += 1
        prov_counts[r["annotation_provenance"]] += 1
        active.append({**r, "td_image": str(dst_im.relative_to(ROOT)).replace("\\", "/")})

    (out_d / "data.yaml").write_text(
        yaml.safe_dump({
            "path": "training_data/corner_detection",
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": 1,
            "names": ["document_or_card"],
            "kpt_shape": [4, 3],
            "flip_idx": [1, 0, 3, 2],
        }, sort_keys=False),
        encoding="utf-8",
    )
    write_jsonl(out_d / "manifest.jsonl", active)
    write_jsonl(out_d / "excluded_samples.jsonl", excluded)
    (out_d / "class_distribution.json").write_text(json.dumps({"splits": dict(sp_counts), "provenance": dict(prov_counts)}, indent=2), encoding="utf-8")
    summary["tasks"]["corner_detection"] = {"splits": dict(sp_counts), "provenance": dict(prov_counts), "excluded": len(excluded)}

    # -----------------------------------------------------------------------
    # 4. ORIENTATION CLASSIFICATION (ImageFolder 0/90/180/270)
    # -----------------------------------------------------------------------
    out_d = TDATA / "orientation"
    reset_dir(out_d)
    active = []
    sp_counts, cls_counts = Counter(), Counter()
    for r in by_task["orientation"]:
        if r["excluded_reason"]:
            continue
        sp = r["global_split"]
        lbl = r["class_label"]
        src_im = ROOT / r["image_path"]
        dst_im = out_d / sp / lbl / src_im.name
        track_link(src_im, dst_im)
        sp_counts[sp] += 1
        cls_counts[lbl] += 1
        active.append({**r, "td_image": str(dst_im.relative_to(ROOT)).replace("\\", "/")})
    shutil.copy2(DATASETS / "shared/orientation/metadata.json", out_d / "metadata.json")
    write_jsonl(out_d / "manifest.jsonl", active)
    (out_d / "class_distribution.json").write_text(json.dumps({"splits": dict(sp_counts), "classes": dict(cls_counts)}, indent=2), encoding="utf-8")
    summary["tasks"]["orientation"] = {"splits": dict(sp_counts), "classes": dict(cls_counts), "excluded": 0}

    # -----------------------------------------------------------------------
    # 5. FIELD DETECTION (YOLOv8s, unified 27 canonical classes, non-mirrored)
    # -----------------------------------------------------------------------
    out_d = TDATA / "field_detection"
    reset_dir(out_d)
    for sp in ["train", "val", "test"]:
        (out_d / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_d / "labels" / sp).mkdir(parents=True, exist_ok=True)
    active, excluded = [], []
    sp_counts, cls_counts = Counter(), Counter()
    for r in by_task["field_detection"]:
        if r["excluded_reason"]:
            excluded.append(r)
            continue
        sp = r["global_split"]
        s_ds = r["source_dataset"]
        raw_names = src_field_names[s_ds]
        name_map = FIELD_NAME_MAP[s_ds]
        src_im = ROOT / r["image_path"]
        src_lb = ROOT / r["label_path"]
        new_lines = []
        for ln in src_lb.read_text(encoding="utf-8").splitlines():
            p = ln.strip().split()
            if len(p) != 5:
                continue
            rcid = int(p[0])
            if rcid < 0 or rcid >= len(raw_names):
                continue
            rname = raw_names[rcid]
            cname = name_map.get(rname)
            if cname is None:
                continue
            ncid = FIELD_IDX[cname]
            xc, yc, bw, bh = map(float, p[1:5])
            x1, y1 = max(0.0, xc - bw / 2.0), max(0.0, yc - bh / 2.0)
            x2, y2 = min(1.0, xc + bw / 2.0), min(1.0, yc + bh / 2.0)
            nw, nh = x2 - x1, y2 - y1
            if nw < 0.002 or nh < 0.002:
                continue
            new_lines.append(f"{ncid} {(x1+x2)/2.0:.6f} {(y1+y2)/2.0:.6f} {nw:.6f} {nh:.6f}")
            cls_counts[cname] += 1
        if not new_lines:
            excluded.append({**r, "excluded_reason": "empty_after_remap"})
            continue
        out_name = f"{s_ds}_{r['orig_split']}_{src_im.stem}{src_im.suffix.lower()}"
        dst_im = out_d / "images" / sp / out_name
        dst_lb = out_d / "labels" / sp / f"{Path(out_name).stem}.txt"
        track_link(src_im, dst_im)
        dst_lb.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        sp_counts[sp] += 1
        active.append({**r, "td_image": str(dst_im.relative_to(ROOT)).replace("\\", "/")})

    (out_d / "data.yaml").write_text(
        yaml.safe_dump({
            "path": "training_data/field_detection",
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(FIELD_CANONICAL),
            "names": FIELD_CANONICAL,
        }, sort_keys=False),
        encoding="utf-8",
    )
    write_jsonl(out_d / "manifest.jsonl", active)
    write_jsonl(out_d / "excluded_samples.jsonl", excluded)
    (out_d / "class_distribution.json").write_text(json.dumps({"splits": dict(sp_counts), "classes": dict(cls_counts)}, indent=2), encoding="utf-8")
    summary["tasks"]["field_detection"] = {"splits": dict(sp_counts), "classes": dict(cls_counts), "excluded": len(excluded)}

    # -----------------------------------------------------------------------
    # 6. TEXT DETECTION (VinText hardlinked + JSONL annotations)
    # -----------------------------------------------------------------------
    out_d = TDATA / "text_detection"
    reset_dir(out_d)
    vt_det_dir = DATASETS / "shared/vintext/detection"
    det_lines: Dict[str, List[str]] = {}
    for sp in ["train", "val", "test"]:
        (out_d / "images" / sp).mkdir(parents=True, exist_ok=True)
        for ln in (vt_det_dir / f"{sp}_det.txt").read_text(encoding="utf-8").splitlines():
            if "\t" in ln:
                rel_im, raw_json = ln.split("\t", 1)
                det_lines[Path(rel_im).name] = raw_json

    active = []
    sp_counts = Counter()
    poly_counts = Counter()
    det_split_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in by_task["text_detection"]:
        sp = r["global_split"]
        src_im = ROOT / r["image_path"]
        dst_im = out_d / "images" / sp / src_im.name
        track_link(src_im, dst_im)
        polys = json.loads(det_lines.get(src_im.name, "[]"))
        parsed_polys = []
        for p in polys:
            txt = p.get("transcription", "")
            ign = txt == "###"
            parsed_polys.append({"points": p["points"], "transcription": txt, "ignore": ign})
            poly_counts["ignored" if ign else "readable"] += 1
        det_split_rows[sp].append({
            "image": f"images/{sp}/{src_im.name}",
            "polygons": parsed_polys,
        })
        sp_counts[sp] += 1
        active.append({**r, "td_image": str(dst_im.relative_to(ROOT)).replace("\\", "/")})

    for sp, rows in det_split_rows.items():
        write_jsonl(out_d / f"{sp}_det.jsonl", rows)
    write_jsonl(out_d / "manifest.jsonl", active)
    (out_d / "class_distribution.json").write_text(json.dumps({"splits": dict(sp_counts), "polygons": dict(poly_counts), "license": "AGPL-3.0"}, indent=2), encoding="utf-8")
    summary["tasks"]["text_detection"] = {"splits": dict(sp_counts), "polygons": dict(poly_counts), "excluded": 0}

    # -----------------------------------------------------------------------
    # 7. TEXT RECOGNITION (Clean VietOCR manifests + hardlinked crops)
    # -----------------------------------------------------------------------
    out_d = TDATA / "text_recognition"
    reset_dir(out_d)
    active, excluded = [], []
    sp_counts = Counter()
    src_counts = Counter()
    gt_all: Dict[str, List[str]] = defaultdict(list)
    gt_id_card: Dict[str, List[str]] = defaultdict(list)
    gt_vn_real: Dict[str, List[str]] = defaultdict(list)

    for r in by_task["text_recognition"]:
        if r["excluded_reason"]:
            excluded.append(r)
            continue
        sp = r["global_split"]
        txt = r.get("transcription", "").replace("\t", " ").replace("\n", " ").strip()
        if not txt:
            excluded.append({**r, "excluded_reason": "empty_transcription"})
            continue
        src_im = ROOT / r["image_path"]
        if not src_im.exists():
            excluded.append({**r, "excluded_reason": "missing_image"})
            continue
        s_ds = r["source_dataset"]
        dst_rel = f"images/{sp}/{s_ds}/{src_im.name}"
        dst_im = out_d / dst_rel
        track_link(src_im, dst_im)

        line_str = f"{dst_rel}\t{txt}"
        gt_all[sp].append(line_str)
        if s_ds != "vintext_rec":
            gt_id_card[sp].append(line_str)
        if s_ds in {"cccd_rec", "gplx_rec", "bhyt_rec"}:
            gt_vn_real[sp].append(line_str)

        sp_counts[sp] += 1
        src_counts[s_ds] += 1
        active.append({**r, "td_image": str(dst_im.relative_to(ROOT)).replace("\\", "/")})

    for prefix, buckets in [("all", gt_all), ("id_card", gt_id_card), ("vn_id_real", gt_vn_real)]:
        for sp in ["train", "val", "test"]:
            (out_d / f"{prefix}_{sp}_gt.txt").write_text(
                "\n".join(buckets[sp]) + ("\n" if buckets[sp] else ""), encoding="utf-8"
            )
    write_jsonl(out_d / "manifest.jsonl", active)
    write_jsonl(out_d / "excluded_samples.jsonl", excluded)
    (out_d / "class_distribution.json").write_text(
        json.dumps({"splits_all": dict(sp_counts), "by_source": dict(src_counts), "subsets": {
            "vn_id_real": {sp: len(gt_vn_real[sp]) for sp in ["train", "val", "test"]},
            "id_card": {sp: len(gt_id_card[sp]) for sp in ["train", "val", "test"]},
            "all_with_vintext": {sp: len(gt_all[sp]) for sp in ["train", "val", "test"]},
        }}, indent=2),
        encoding="utf-8",
    )
    summary["tasks"]["text_recognition"] = {
        "splits_all": dict(sp_counts),
        "by_source": dict(src_counts),
        "excluded": len(excluded),
    }

    # -----------------------------------------------------------------------
    # 8. KIE (Canonical BIO NER for PhoBERT)
    # -----------------------------------------------------------------------
    out_d = TDATA / "kie"
    reset_dir(out_d)
    kie_labels = ["O"] + [f"{p}-{e}" for e in KIE_ENTITIES for p in ("B", "I")]
    lbl_meta = {
        "labels": kie_labels,
        "label2id": {l: i for i, l in enumerate(kie_labels)},
        "id2label": {str(i): l for i, l in enumerate(kie_labels)},
    }
    (out_d / "labels.json").write_text(json.dumps(lbl_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Cache source JSONL lines per file
    jsonl_cache: Dict[str, List[Dict[str, Any]]] = {}
    active, excluded = [], []
    sp_counts, ent_counts = Counter(), Counter()
    by_sp_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_sp_real_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for r in by_task["kie"]:
        if r["excluded_reason"]:
            excluded.append(r)
            continue
        jp = r["jsonl_path"]
        if jp not in jsonl_cache:
            jsonl_cache[jp] = [json.loads(l) for l in (ROOT / jp).read_text(encoding="utf-8").splitlines() if l.strip()]
        raw_obj = jsonl_cache[jp][r["line_index"]]
        toks = raw_obj["tokens"]
        remapped_tags = remap_kie_tags(raw_obj["ner_tags"])
        if len(toks) != len(remapped_tags) or not toks:
            excluded.append({**r, "excluded_reason": "token_tag_mismatch"})
            continue
        sp = r["global_split"]
        out_obj = {
            "sample_id": r["sample_id"],
            "doc_type": r["doc_type"],
            "source_dataset": r["source_dataset"],
            "is_synthetic": r["is_synthetic"],
            "tokens": toks,
            "ner_tags": remapped_tags,
        }
        by_sp_rows[sp].append(out_obj)
        if not r["is_synthetic"]:
            by_sp_real_rows[sp].append(out_obj)
        for t in remapped_tags:
            if t.startswith("B-"):
                ent_counts[t[2:]] += 1
        sp_counts[sp] += 1
        active.append(r)

    for sp in ["train", "val", "test"]:
        write_jsonl(out_d / f"{sp}.jsonl", by_sp_rows[sp])
        write_jsonl(out_d / f"{sp}_real_only.jsonl", by_sp_real_rows[sp])
    write_jsonl(out_d / "manifest.jsonl", active)
    write_jsonl(out_d / "excluded_samples.jsonl", excluded)
    (out_d / "class_distribution.json").write_text(
        json.dumps({
            "splits_all": dict(sp_counts),
            "splits_real_only": {sp: len(by_sp_real_rows[sp]) for sp in ["train", "val", "test"]},
            "entity_counts": dict(ent_counts),
            "num_labels": len(kie_labels),
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary["tasks"]["kie"] = {
        "splits_all": dict(sp_counts),
        "splits_real_only": {sp: len(by_sp_real_rows[sp]) for sp in ["train", "val", "test"]},
        "entity_counts": dict(ent_counts),
        "excluded": len(excluded),
    }

    # Save global summary
    (META / "training_data_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    build_all()
