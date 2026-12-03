"""Standardize datasets into datasets/processed/ without modifying original raw data.

Outputs:
- datasets/processed/document_detection/ (YOLO11 Detection data.yaml + remapped labels)
- datasets/processed/document_segmentation/ (YOLO Segmentation from MIDV-500 HF + Passport Segmentation)
- datasets/processed/text_detection/ (ICDAR/PaddleOCR format from VinText)
- datasets/processed/information_extraction/ (JSONL BIO format for VietNerm CCCD & GPLX)
- datasets/processed/mrz_recognition/ (Image + TXT/JSON from MRZ detection dataset)
- datasets/evaluation/end_to_end/ (Schema template & README)
"""

import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "datasets" / "processed"
METADATA = ROOT / "datasets" / "metadata"


def standardize_cccd_detection() -> dict:
    """Create processed YOLO11 Document Detection & Field Detection views (copying or hardlinking without touching New folder/cccd)."""
    src = ROOT / "New folder" / "cccd"
    dst = PROCESSED / "document_detection" / "cccd_v7"
    if not src.exists():
        return {"status": "SKIPPED", "reason": "New folder/cccd not found"}

    unified_names = [
        "cccd_front",
        "cccd_back",
        "cancuoc_front",
        "cancuoc_back",
        "cmnd_front",
        "cmnd_back",
        "gplx_front",
        "gplx_back",
        "passport_info_page",
    ]
    counts = {}
    for sp in ["train", "valid", "test"]:
        (dst / sp / "images").mkdir(parents=True, exist_ok=True)
        (dst / sp / "labels").mkdir(parents=True, exist_ok=True)
        imgs = sorted((src / sp / "images").glob("*"))
        kept = 0
        for im in imgs:
            lbl = src / sp / "labels" / f"{im.stem}.txt"
            out_im = dst / sp / "images" / im.name
            out_lb = dst / sp / "labels" / f"{im.stem}.txt"
            if not out_im.exists():
                try:
                    os.link(im, out_im)
                except OSError:
                    shutil.copy2(im, out_im)
            # Keep only class 0 ('cccd' -> provisional class 0 'cccd_front'); preserve original annotations in New folder/cccd
            new_lines = []
            if lbl.exists():
                for ln in lbl.read_text(encoding="utf-8").splitlines():
                    parts = ln.strip().split()
                    if parts and parts[0] == "0":
                        new_lines.append(" ".join(parts))
                        kept += 1
            out_lb.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")
        counts[sp] = {"images": len(imgs), "card_boxes": kept}

    data_yaml = {
        "path": str(dst).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(unified_names),
        "names": unified_names,
        "note": "Remapped card-level class 'cccd' -> 'cccd_front' (provisional). Original 14-class field+card dataset preserved in New folder/cccd.",
    }
    (dst / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {"status": "OK", "path": str(dst), "splits": counts}


def standardize_vintext_detection() -> dict:
    """Export VinText labels to PaddleOCR/ICDAR format in datasets/processed/text_detection/vintext."""
    vdir = ROOT / "New folder" / "vintext" / "vietnamese"
    dst = PROCESSED / "text_detection" / "vintext"
    if not vdir.exists():
        return {"status": "SKIPPED"}
    dst.mkdir(parents=True, exist_ok=True)

    split_map = {"train": "train_images", "valid": "test_image", "test": "unseen_test_images"}
    stats = {}
    for sp, folder in split_map.items():
        out_lines = []
        imgs = sorted((vdir / folder).glob("*"))
        for im in imgs:
            stem = im.stem[2:] if im.stem.startswith("im") else im.stem
            lp = vdir / "labels" / f"gt_{int(stem)}.txt"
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
            rel_path = f"../../New folder/vintext/vietnamese/{folder}/{im.name}"
            out_lines.append(f"{rel_path}\t{json.dumps(ann_list, ensure_ascii=False)}")
        (dst / f"{sp}_det.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        stats[sp] = len(out_lines)
    return {"status": "OK", "path": str(dst), "splits": stats}


def standardize_vietnerm_jsonl() -> dict:
    """Convert VietNerm CCCD and GPLX JSON files to UTF-8 JSONL BIO format."""
    sources = {
        "vietnerm_cccd": ROOT / "datasets" / "raw" / "vietnerm_cccd",
        "vietnerm_gplx": ROOT / "New folder" / "vietnerm-gplx-dataset",
    }
    out_root = PROCESSED / "information_extraction"
    results = {}
    for name, src in sources.items():
        if not src.exists():
            results[name] = {"status": "MISSING"}
            continue
        dst = out_root / name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "labels.json", dst / "labels.json")
        sp_counts = {}
        for sp in ["train", "test"]:
            raw = json.loads((src / f"{sp}.json").read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "data" in raw:
                raw = raw["data"]
            with open(dst / f"{sp}.jsonl", "w", encoding="utf-8") as f:
                for idx, row in enumerate(raw):
                    rec = {"id": f"{name}_{sp}_{idx:05d}", "tokens": row["tokens"], "ner_tags": row["ner_tags"]}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sp_counts[sp] = len(raw)
        results[name] = {"status": "OK", "path": str(dst), "splits": sp_counts}
    return results


def standardize_midv500_segmentation() -> dict:
    """Convert New folder/midv500 parquet masks into YOLO Segmentation format."""
    src = ROOT / "New folder" / "midv500" / "data"
    dst = PROCESSED / "document_segmentation" / "midv500_hf"
    if not src.exists():
        return {"status": "SKIPPED"}

    counts = {}
    for pf in sorted(src.glob("*.parquet")):
        sp = "valid" if pf.name.startswith("validation") else pf.name.split("-")[0]
        img_dir = dst / sp / "images"
        lbl_dir = dst / sp / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        tbl = pq.read_table(pf)
        pv_col = tbl["pixel_values"].to_pylist()
        lb_col = tbl["label"].to_pylist()
        start_idx = counts.get(sp, 0)
        for i, (pv, lb) in enumerate(zip(pv_col, lb_col)):
            idx = start_idx + i
            out_im = img_dir / f"midv500_{sp}_{idx:04d}.jpg"
            out_lb = lbl_dir / f"midv500_{sp}_{idx:04d}.txt"
            if not out_im.exists():
                arr = np.frombuffer(pv["bytes"], dtype=np.uint8)
                im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if im is not None:
                    cv2.imwrite(str(out_im), im)
            if not out_lb.exists():
                marr = np.frombuffer(lb["bytes"], dtype=np.uint8)
                mask = cv2.imdecode(marr, cv2.IMREAD_GRAYSCALE)
                lines = []
                if mask is not None:
                    h, w = mask.shape[:2]
                    _, bin_m = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)
                    contours, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for cnt in contours:
                        if cv2.contourArea(cnt) < 100:
                            continue
                        eps = 0.01 * cv2.arcLength(cnt, True)
                        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
                        if len(approx) >= 3:
                            pts = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in approx)
                            lines.append(f"0 {pts}")
                out_lb.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts[sp] = start_idx + len(pv_col)

    (dst / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(dst).replace("\\", "/"),
                "train": "train/images",
                "val": "valid/images",
                "nc": 1,
                "names": ["idcard"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return {"status": "OK", "path": str(dst), "splits": counts}


def standardize_mrz_recognition() -> dict:
    """Parse UniqueData MRZ annotations.xml + boxes into Image + TXT/JSONL format."""
    src = ROOT / "datasets" / "raw" / "mrz_detection"
    dst = PROCESSED / "mrz_recognition" / "uniquedata_mrz"
    if not src.exists():
        return {"status": "SKIPPED"}
    (dst / "images").mkdir(parents=True, exist_ok=True)
    tree = ET.parse(src / "annotations.xml")
    root_el = tree.getroot()
    records = []
    gt_lines = []
    for box_img in sorted((src / "boxes").glob("*.png")):
        out_im = dst / "images" / box_img.name
        if not out_im.exists():
            shutil.copy2(box_img, out_im)
    for img_el in root_el.findall(".//image"):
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
    (dst / "mrz_annotations.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    (dst / "gt.txt").write_text("\n".join(gt_lines) + ("\n" if gt_lines else ""), encoding="utf-8")
    return {"status": "OK", "path": str(dst), "boxes": len(list((dst / "images").glob("*.png"))), "xml_records": len(records)}


def standardize_passport_segmentation() -> dict:
    """Convert UniqueData/generated-passports-segmentation parquet to YOLO Segmentation format."""
    src = ROOT / "datasets" / "raw" / "passport_segmentation" / "data"
    dst = PROCESSED / "document_segmentation" / "passport_seg"
    if not src.exists():
        return {"status": "SKIPPED"}

    img_dir = dst / "train" / "images"
    lbl_dir = dst / "train" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for pf in sorted(src.glob("*.parquet")):
        tbl = pq.read_table(pf)
        for i in range(tbl.num_rows):
            im_bytes = tbl["image"][i].as_py()["bytes"]
            w = int(tbl["width"][i].as_py())
            h = int(tbl["height"][i].as_py())
            shapes = tbl["shapes"][i].as_py()

            out_im = img_dir / f"passport_seg_{count:04d}.jpg"
            out_lb = lbl_dir / f"passport_seg_{count:04d}.txt"
            if not out_im.exists():
                arr = np.frombuffer(im_bytes, dtype=np.uint8)
                im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if im is not None:
                    cv2.imwrite(str(out_im), im)

            lines = []
            # Find outer passport zone polygon (first z_order == -1 polygon)
            for stype, pts, z in zip(shapes["type"], shapes["points"], shapes["z_order"]):
                if stype == ["polygon"] and z == -1 and len(pts) >= 3:
                    poly = " ".join(f"{min(max(x / w, 0.0), 1.0):.6f} {min(max(y / h, 0.0), 1.0):.6f}" for x, y in pts)
                    lines.append(f"0 {poly}")
                    break
            out_lb.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            count += 1

    (dst / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(dst).replace("\\", "/"),
                "train": "train/images",
                "val": "train/images",
                "nc": 1,
                "names": ["passport_info_page"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return {"status": "OK", "path": str(dst), "samples": count}


def standardize_synthetic_passport_yolo() -> dict:
    """Convert matched synthetic Vietnamese passport pixel boxes (x1 y1 x2 y2) into normalized YOLO format."""
    src = ROOT / "datasets" / "raw" / "passport_detection"
    dst = PROCESSED / "document_detection" / "passport_fields"
    if not src.exists():
        return {"status": "SKIPPED"}

    img_dir = src / "synthetic_passports"
    lbl_dir = src / "labels"
    matched = sorted(
        p.stem for p in img_dir.glob("*.jpg") if (lbl_dir / f"{p.stem}.txt").exists()
    )
    n = len(matched)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    splits = {
        "train": matched[:n_train],
        "valid": matched[n_train : n_train + n_val],
        "test": matched[n_train + n_val :],
    }

    counts = {}
    for sp, stems in splits.items():
        (dst / sp / "images").mkdir(parents=True, exist_ok=True)
        (dst / sp / "labels").mkdir(parents=True, exist_ok=True)
        boxes_total = 0
        for stem in stems:
            im_src = img_dir / f"{stem}.jpg"
            lb_src = lbl_dir / f"{stem}.txt"
            im_dst = dst / sp / "images" / f"{stem}.jpg"
            lb_dst = dst / sp / "labels" / f"{stem}.txt"
            if not im_dst.exists():
                try:
                    os.link(im_src, im_dst)
                except OSError:
                    shutil.copy2(im_src, im_dst)
            im = cv2.imread(str(im_src))
            if im is None:
                continue
            h, w = im.shape[:2]
            out_lines = []
            for ln in lb_src.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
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
                out_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                boxes_total += 1
            lb_dst.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
        counts[sp] = {"images": len(stems), "boxes": boxes_total}

    (dst / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(dst).replace("\\", "/"),
                "train": "train/images",
                "val": "valid/images",
                "test": "test/images",
                "nc": 9,
                "names": [f"field_{i}" for i in range(9)],
                "note": "Field-level boxes from khoaliamle/Synthetic-Passport-Dataset; see synthetic_passports/labels.txt for text values.",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return {"status": "OK", "path": str(dst), "splits": counts}


def order_corners_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    """Order 4 points strictly as: top_left, top_right, bottom_right, bottom_left."""
    rect = np.zeros((4, 2), dtype=np.float64)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def standardize_corner_detection() -> dict:
    """Convert exact 4-vertex polygons from midv500_hf and passport_seg into YOLO Pose format.

    Skips polygons with != 4 vertices to avoid fabricating inaccurate corners.
    """
    dst_midv = PROCESSED / "corner_detection" / "midv500_hf_4corner"
    dst_pass = PROCESSED / "corner_detection" / "passport_seg_4corner"

    midv_stats = {"train_kept": 0, "train_skipped_non4": 0, "valid_kept": 0, "valid_skipped_non4": 0}
    src_midv = PROCESSED / "document_segmentation" / "midv500_hf"
    if src_midv.exists():
        for sp in ["train", "valid"]:
            (dst_midv / sp / "images").mkdir(parents=True, exist_ok=True)
            (dst_midv / sp / "labels").mkdir(parents=True, exist_ok=True)
            for lb in sorted((src_midv / sp / "labels").glob("*.txt")):
                lines = [l.strip() for l in lb.read_text(encoding="utf-8").splitlines() if l.strip()]
                if len(lines) != 1:
                    midv_stats[f"{sp}_skipped_non4"] += 1
                    continue
                vals = [float(v) for v in lines[0].split()[1:]]
                if len(vals) != 8:
                    midv_stats[f"{sp}_skipped_non4"] += 1
                    continue
                pts = order_corners_tl_tr_br_bl(np.array(vals, dtype=np.float64).reshape(4, 2))
                xmin, ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
                xmax, ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
                xc, yc = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
                bw, bh = xmax - xmin, ymax - ymin
                kpts = []
                for x, y in pts:
                    vis = 1 if (x <= 0.002 or x >= 0.998 or y <= 0.002 or y >= 0.998) else 2
                    kpts.append(f"{x:.6f} {y:.6f} {vis}")
                pose_line = f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} " + " ".join(kpts) + "\n"
                im_src = src_midv / sp / "images" / f"{lb.stem}.jpg"
                im_dst = dst_midv / sp / "images" / f"{lb.stem}.jpg"
                if not im_dst.exists() and im_src.exists():
                    try:
                        os.link(im_src, im_dst)
                    except OSError:
                        shutil.copy2(im_src, im_dst)
                (dst_midv / sp / "labels" / lb.name).write_text(pose_line, encoding="utf-8")
                midv_stats[f"{sp}_kept"] += 1
        (dst_midv / "data.yaml").write_text(
            yaml.safe_dump(
                {
                    "path": str(dst_midv).replace("\\", "/"),
                    "train": "train/images",
                    "val": "valid/images",
                    "nc": 1,
                    "names": ["idcard"],
                    "kpt_shape": [4, 3],
                    "flip_idx": [1, 0, 3, 2],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    pass_kept = 0
    src_pass = PROCESSED / "document_segmentation" / "passport_seg"
    if src_pass.exists():
        (dst_pass / "train" / "images").mkdir(parents=True, exist_ok=True)
        (dst_pass / "train" / "labels").mkdir(parents=True, exist_ok=True)
        for lb in sorted((src_pass / "train" / "labels").glob("*.txt")):
            lines = [l.strip() for l in lb.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(lines) != 1:
                continue
            vals = [float(v) for v in lines[0].split()[1:]]
            if len(vals) != 8:
                continue
            pts = order_corners_tl_tr_br_bl(np.array(vals, dtype=np.float64).reshape(4, 2))
            xmin, ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
            xmax, ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
            xc, yc = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
            bw, bh = xmax - xmin, ymax - ymin
            kpts = [f"{x:.6f} {y:.6f} 2" for x, y in pts]
            pose_line = f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} " + " ".join(kpts) + "\n"
            im_src = src_pass / "train" / "images" / f"{lb.stem}.jpg"
            im_dst = dst_pass / "train" / "images" / f"{lb.stem}.jpg"
            if not im_dst.exists() and im_src.exists():
                try:
                    os.link(im_src, im_dst)
                except OSError:
                    shutil.copy2(im_src, im_dst)
            (dst_pass / "train" / "labels" / lb.name).write_text(pose_line, encoding="utf-8")
            pass_kept += 1
        (dst_pass / "data.yaml").write_text(
            yaml.safe_dump(
                {
                    "path": str(dst_pass).replace("\\", "/"),
                    "train": "train/images",
                    "val": "train/images",
                    "nc": 1,
                    "names": ["passport_info_page"],
                    "kpt_shape": [4, 3],
                    "flip_idx": [1, 0, 3, 2],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    return {"midv500_hf_4corner": midv_stats, "passport_seg_4corner": pass_kept}


def setup_e2e_evaluation() -> dict:
    e2e_dir = ROOT / "datasets" / "evaluation" / "end_to_end"
    e2e_dir.mkdir(parents=True, exist_ok=True)
    schema = {
        "sample_id": "string",
        "image_path": "string",
        "document_class": "cccd_front | cccd_back | cancuoc_front | cancuoc_back | cmnd_front | cmnd_back | gplx_front | gplx_back | passport_info_page",
        "corners_xy": [[0, 0], [0, 0], [0, 0], [0, 0]],
        "fields": {
            "id_number": "string",
            "full_name": "string",
            "date_of_birth": "DD/MM/YYYY",
            "sex": "string",
            "nationality": "string",
            "place_of_origin": "string",
            "place_of_residence": "string",
            "issue_date": "DD/MM/YYYY",
            "expiry_date": "DD/MM/YYYY",
            "mrz_lines": [],
        },
        "note": "Placeholder schema for End-to-End evaluation. Populate only with authorized/synthetic or anonymized test samples.",
    }
    (e2e_dir / "ground_truth_schema.json").write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"status": "OK", "path": str(e2e_dir)}


def main() -> None:
    summary = {
        "cccd_detection": standardize_cccd_detection(),
        "vintext_detection": standardize_vintext_detection(),
        "vietnerm": standardize_vietnerm_jsonl(),
        "midv500_segmentation": standardize_midv500_segmentation(),
        "passport_segmentation": standardize_passport_segmentation(),
        "corner_detection": standardize_corner_detection(),
        "passport_fields": standardize_synthetic_passport_yolo(),
        "mrz_recognition": standardize_mrz_recognition(),
        "end_to_end": setup_e2e_evaluation(),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
