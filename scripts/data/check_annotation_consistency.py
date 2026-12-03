"""Cross-task semantic consistency check & unified annotation_audit.json generator."""

import json
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
METADATA = DATASETS / "metadata"


def check_field_inside_document_box(doc_type: str) -> Dict[str, Any]:
    det_dir = DATASETS / doc_type / "detection"
    fld_dir = DATASETS / doc_type / "field_detection"
    if not det_dir.exists() or not fld_dir.exists():
        return {"status": "SKIPPED"}

    checked = contained = outside = 0
    for sp in ["train", "val", "test"]:
        for det_lb in sorted((det_dir / "labels" / sp).glob("*.txt")):
            fld_lb = fld_dir / "labels" / sp / det_lb.name
            if not fld_lb.exists():
                continue
            dlines = [l.split() for l in det_lb.read_text().splitlines() if len(l.split()) == 5]
            if not dlines:
                continue
            checked += 1
            dxc, dyc, dbw, dbh = [float(x) for x in dlines[0][1:5]]
            dx1, dy1, dx2, dy2 = dxc - dbw / 2 - 0.01, dyc - dbh / 2 - 0.01, dxc + dbw / 2 + 0.01, dyc + dbh / 2 + 0.01
            all_in = True
            for ln in fld_lb.read_text().splitlines():
                p = ln.split()
                if len(p) != 5:
                    continue
                fx, fy, fw, fh = [float(x) for x in p[1:5]]
                if fx - fw / 2 < dx1 or fy - fh / 2 < dy1 or fx + fw / 2 > dx2 or fy + fh / 2 > dy2:
                    all_in = False
                    break
            if all_in:
                contained += 1
            else:
                outside += 1
    return {"paired_images": checked, "fields_fully_inside_doc_box": contained, "fields_outside_doc_box": outside}


def check_ocr_file_integrity(doc_type: str) -> Dict[str, Any]:
    rec_dir = DATASETS / doc_type / "recognition"
    gt = rec_dir / "gt.txt"
    if not gt.exists():
        return {"status": "MISSING_GT"}
    lines = [ln for ln in gt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad_fmt = missing_img = empty_txt = metadata_leak = 0
    for ln in lines:
        if "\t" not in ln:
            bad_fmt += 1
            continue
        rel, txt = ln.split("\t", 1)
        if not (rec_dir / rel).exists():
            missing_img += 1
        if not txt.strip():
            empty_txt += 1
        if "\t" in txt or "confidence" in txt.lower():
            metadata_leak += 1
    return {
        "gt_lines": len(lines),
        "bad_fmt": bad_fmt,
        "missing_img": missing_img,
        "empty_txt": empty_txt,
        "metadata_leak": metadata_leak,
    }


def main() -> None:
    consistency = {
        "doc_field_containment": {
            "gplx": check_field_inside_document_box("gplx"),
            "bhyt": check_field_inside_document_box("bhyt"),
        },
        "ocr_integrity": {
            doc: check_ocr_file_integrity(doc)
            for doc in ["cccd", "gplx", "bhyt", "hc"]
        },
    }

    # Combine all sub-audits into datasets/metadata/annotation_audit.json
    sub_files = {
        "dataset_audit": METADATA / "dataset_audit.json",
        "ocr_annotation_audit": METADATA / "ocr_annotation_audit.json",
        "cccd_field_audit": METADATA / "cccd_field_audit.json",
        "bhyt_orientation_audit": METADATA / "bhyt_orientation_audit.json",
        "hc_field_audit": METADATA / "hc_field_audit.json",
        "kie_audit": METADATA / "kie_audit.json",
        "corner_audit": METADATA / "corner_audit.json",
        "segmentation_audit": METADATA / "segmentation_audit.json",
        "leakage_audit": METADATA / "leakage_audit.json",
    }
    combined: Dict[str, Any] = {"cross_task_consistency": consistency}
    for key, fp in sub_files.items():
        if fp.exists():
            data = json.loads(fp.read_text(encoding="utf-8"))
            # Avoid duplicating giant sample arrays in summary audit
            if key in {"cccd_field_audit", "bhyt_orientation_audit"} and "samples" in data:
                data = {k: v for k, v in data.items() if k != "samples"}
            combined[key] = data

    (METADATA / "annotation_audit.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(consistency, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
