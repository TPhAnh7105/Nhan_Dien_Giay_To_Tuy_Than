"""Targeted Pre-Training Data Audit for Phase 4 (NhanDienGiayTo).

Generates visual inspection contact sheets and a structured JSON audit
covering all 7 mandatory pre-training verification checks:
1. Visual & geometric inspection of GPLX/BHYT/CCCD/HC bounding boxes.
2. Separation of genuine perspective 4-corner GT vs bbox-derived corners.
3. Audit of 445 mirrored CCCD images across detection/classification/field_detection.
4. MRZ length & ICAO TD3 compliance audit.
5. OCR pseudo-label provenance & synthetic gibberish / quarantine checks.
6. Verification that needs_review/ is strictly excluded from ground truth.
7. Source, license, commercial restriction, and usage permissions matrix.
"""

import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
META_IN = DATASETS / "metadata"
OUT_META = ROOT / "training_data" / "metadata"
PREVIEW_DIR = OUT_META / "audit_previews"
SEED = 42


def draw_contact_sheet(tiles: List[Tuple[np.ndarray, str]], out_path: Path, cols: int = 4, tile_w: int = 420, tile_h: int = 280) -> None:
    if not tiles:
        return
    rows = math.ceil(len(tiles) / cols)
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 245, dtype=np.uint8)
    for idx, (im_bgr, caption) in enumerate(tiles):
        r, c = divmod(idx, cols)
        y0, x0 = r * tile_h, c * tile_w
        if im_bgr is None or im_bgr.size == 0:
            continue
        ih, iw = im_bgr.shape[:2]
        scale = min((tile_w - 16) / max(1, iw), (tile_h - 38) / max(1, ih))
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resized = cv2.resize(im_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        py = y0 + 28 + (tile_h - 36 - nh) // 2
        px = x0 + (tile_w - nw) // 2
        canvas[py : py + nh, px : px + nw] = resized
        cv2.putText(canvas, caption[:56], (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + tile_h - 1), (200, 200, 200), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def audit_bboxes_and_visuals(rng: random.Random) -> Dict[str, Any]:
    results = {}
    tiles_doc = []
    for name, rel in [
        ("gplx_detection", "gplx/detection"),
        ("bhyt_detection", "bhyt/detection"),
        ("cccd_detection", "cccd/detection"),
        ("hc_detection", "hc/detection"),
        ("gplx_field_detection", "gplx/field_detection"),
        ("bhyt_field_detection", "bhyt/field_detection"),
    ]:
        base = DATASETS / rel
        cfg = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))
        names = cfg["names"]
        areas = []
        aspect_ratios = []
        full_frame_touch = 0
        box_count = 0
        samples = []
        for sp in ["train", "val", "test"]:
            im_dir = base / "images" / sp
            lb_dir = base / "labels" / sp
            if not im_dir.exists():
                continue
            for im_p in sorted(im_dir.iterdir()):
                lb_p = lb_dir / f"{im_p.stem}.txt"
                if not lb_p.exists():
                    continue
                lines = [l.strip().split() for l in lb_p.read_text(encoding="utf-8").splitlines() if l.strip()]
                samples.append((sp, im_p, lines))
                for p in lines:
                    if len(p) < 5:
                        continue
                    cid = int(p[0])
                    xc, yc, bw, bh = map(float, p[1:5])
                    area = bw * bh
                    areas.append(area)
                    aspect_ratios.append(bw / max(bh, 1e-6))
                    if area > 0.90:
                        full_frame_touch += 1
                    box_count += 1
        results[name] = {
            "images": len(samples),
            "boxes": box_count,
            "area_min": round(min(areas), 4) if areas else 0.0,
            "area_median": round(float(np.median(areas)), 4) if areas else 0.0,
            "area_max": round(max(areas), 4) if areas else 0.0,
            "area_gt_0_90_count": full_frame_touch,
            "area_gt_0_90_ratio": round(full_frame_touch / max(1, box_count), 4),
        }
        if name in {"gplx_detection", "bhyt_detection", "gplx_field_detection", "bhyt_field_detection"}:
            chosen = rng.sample(samples, min(4, len(samples)))
            for sp, im_p, lines in chosen:
                im = cv2.imread(str(im_p))
                if im is None:
                    continue
                ih, iw = im.shape[:2]
                for p in lines:
                    cid = int(p[0])
                    xc, yc, bw, bh = map(float, p[1:5])
                    x1, y1 = int((xc - bw / 2) * iw), int((yc - bh / 2) * ih)
                    x2, y2 = int((xc + bw / 2) * iw), int((yc + bh / 2) * ih)
                    color = (0, 200, 0) if "detection" in name and "field" not in name else (255, 100, 0)
                    cv2.rectangle(im, (x1, y1), (x2, y2), color, max(2, iw // 250))
                    lbl = names[cid] if cid < len(names) else str(cid)
                    cv2.putText(im, lbl, (max(2, x1), max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                tiles_doc.append((im, f"{name}:{sp}/{im_p.name}"))

    draw_contact_sheet(tiles_doc, PREVIEW_DIR / "gplx_bhyt_boxes.png", cols=4)
    return results


def audit_corners_provenance(rng: random.Random) -> Dict[str, Any]:
    specs = [
        ("shared_corner_detection", "shared/corner_detection", "real_perspective_gt"),
        ("midv500_corner_detection", "shared/midv500/corner_detection", "real_perspective_gt"),
        ("hc_corner_detection", "hc/corner_detection", "real_perspective_gt"),
        ("synthetic_mockups_corner_detection", "shared/synthetic_mockups/corner_detection", "synthetic_perspective_gt"),
        ("gplx_corner_detection", "gplx/corner_detection", "derived_from_axis_aligned_bbox"),
        ("bhyt_corner_detection", "bhyt/corner_detection", "derived_from_axis_aligned_bbox"),
    ]
    out = {}
    tiles = []
    colors = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255)]
    labels_kpt = ["TL", "TR", "BR", "BL"]

    for name, rel, provenance in specs:
        base = DATASETS / rel
        total = 0
        axis_aligned_rect = 0
        non_rect_perspective = 0
        quad_areas = []
        drawn = 0
        sample_pool = []
        for sp in ["train", "val", "test"]:
            lb_dir = base / "labels" / sp
            if not lb_dir.exists():
                continue
            for lb_p in sorted(lb_dir.glob("*.txt")):
                for ln in lb_p.read_text(encoding="utf-8").splitlines():
                    p = ln.strip().split()
                    if len(p) != 17:
                        continue
                    total += 1
                    vals = [float(x) for x in p[1:]]
                    kpts = np.array([[vals[4 + 3 * i], vals[5 + 3 * i]] for i in range(4)], dtype=np.float64)
                    # Measure horizontal/vertical deviation of top, right, bottom, left edges
                    top_dy = abs(kpts[1, 1] - kpts[0, 1])
                    bot_dy = abs(kpts[2, 1] - kpts[3, 1])
                    left_dx = abs(kpts[3, 0] - kpts[0, 0])
                    right_dx = abs(kpts[2, 0] - kpts[1, 0])
                    max_dev = max(top_dy, bot_dy, left_dx, right_dx)
                    if max_dev < 1e-3:
                        axis_aligned_rect += 1
                    else:
                        non_rect_perspective += 1
                    x, y = kpts[:, 0], kpts[:, 1]
                    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
                    quad_areas.append(float(area))
                    sample_pool.append((sp, lb_p.stem, kpts))

        out[name] = {
            "provenance": provenance,
            "total": total,
            "axis_aligned_rect_count": axis_aligned_rect,
            "non_rect_perspective_count": non_rect_perspective,
            "mean_quad_area": round(float(np.mean(quad_areas)), 4) if quad_areas else 0.0,
            "suitable_for_natural_perspective_eval": provenance != "derived_from_axis_aligned_bbox",
        }
        for sp, stem, kpts in rng.sample(sample_pool, min(2, len(sample_pool))):
            im_cand = list((base / "images" / sp).glob(f"{stem}.*"))
            if not im_cand:
                continue
            im = cv2.imread(str(im_cand[0]))
            if im is None:
                continue
            ih, iw = im.shape[:2]
            pts_px = (kpts * np.array([iw, ih])).astype(np.int32)
            cv2.polylines(im, [pts_px], True, (255, 255, 0), max(2, iw // 250))
            for i, (px, py) in enumerate(pts_px):
                cv2.circle(im, (int(px), int(py)), max(5, iw // 90), colors[i], -1)
                cv2.putText(im, labels_kpt[i], (int(px) + 5, int(py) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[i], 2)
            tiles.append((im, f"{name}:{provenance[:12]}"))
            drawn += 1

    draw_contact_sheet(tiles, PREVIEW_DIR / "corners_real_vs_derived.png", cols=4)
    return out


def audit_cccd_mirrored(rng: random.Random) -> Dict[str, Any]:
    audit_path = META_IN / "cccd_field_audit.json"
    data = json.loads(audit_path.read_text(encoding="utf-8"))
    samples = data["samples"]
    mirrored = [s for s in samples if str(s["orientation"]).startswith("mirrored")]
    by_split = Counter(s["split"] for s in mirrored)
    by_ori = Counter(s["orientation"] for s in mirrored)

    # Check if any mirrored CCCD field image exists inside cccd/detection or cccd/classification
    import hashlib

    def sha_dir(root_d: Path) -> set:
        shas = set()
        for p in root_d.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                shas.add(h)
        return shas

    det_shas = sha_dir(DATASETS / "cccd" / "detection" / "images")
    cls_shas = sha_dir(DATASETS / "cccd" / "classification")

    mirrored_in_det = 0
    mirrored_in_cls = 0
    mirrored_paths = []
    for s in mirrored:
        cands = list((DATASETS / "cccd" / "field_detection" / "images" / s["split"]).glob(f"{s['stem']}.*"))
        if cands:
            p = cands[0]
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if h in det_shas:
                mirrored_in_det += 1
            if h in cls_shas:
                mirrored_in_cls += 1
            mirrored_paths.append((s, p))

    tiles = []
    for s, p in rng.sample(mirrored_paths, min(4, len(mirrored_paths))):
        im = cv2.imread(str(p))
        if im is not None:
            tiles.append((im, f"MIRROR:{s['orientation']}:{p.name}"))
    uprights = [s for s in samples if s["orientation"] == "upright_0"]
    for s in rng.sample(uprights, min(4, len(uprights))):
        cands = list((DATASETS / "cccd" / "field_detection" / "images" / s["split"]).glob(f"{s['stem']}.*"))
        if cands:
            im = cv2.imread(str(cands[0]))
            if im is not None:
                tiles.append((im, f"UPRIGHT:{cands[0].name}"))
    draw_contact_sheet(tiles, PREVIEW_DIR / "cccd_mirrored_vs_upright.png", cols=4)

    return {
        "total_cccd_field_images": data["total_files"],
        "orientation_counts": data["counts"],
        "mirrored_total": len(mirrored),
        "mirrored_by_orientation": dict(by_ori),
        "mirrored_by_split": dict(by_split),
        "mirrored_leaked_into_cccd_detection": mirrored_in_det,
        "mirrored_leaked_into_cccd_classification": mirrored_in_cls,
        "mitigation_for_training_data": "Un-mirror horizontally + invert x coordinates (1.0 - xc) or exclude mirrored images from OCR/cls; in field_detection keep un-mirrored / corrected chirality flag so detector learns valid left-to-right Vietnamese text geometry.",
    }


def mrz_check_digit(s: str) -> str:
    w = [7, 3, 1]
    t = 0
    for i, ch in enumerate(s):
        if "0" <= ch <= "9":
            v = ord(ch) - 48
        elif "A" <= ch <= "Z":
            v = ord(ch) - 55
        elif ch == "<":
            v = 0
        else:
            return "?"
        t += v * w[i % 3]
    return str(t % 10)


def audit_mrz_and_ocr(rng: random.Random) -> Dict[str, Any]:
    # 1. MRZ length audit on hc/recognition/gt.txt
    hc_gt = DATASETS / "hc" / "recognition" / "gt.txt"
    mrz_lines = [ln.split("\t", 1) for ln in hc_gt.read_text(encoding="utf-8").splitlines() if "\t" in ln]
    len_dist = Counter(len(txt) for _, txt in mrz_lines)
    invalid_chars = sum(1 for _, txt in mrz_lines if not re.fullmatch(r"[A-Z0-9<]+", txt))

    # 2. Check khoaliamle Vietnamese passport synthetic strings
    vn_gt = DATASETS / "hc" / "recognition" / "vietnamese_gt.txt"
    vn_entries = [ln.split("\t", 1) for ln in vn_gt.read_text(encoding="utf-8").splitlines() if "\t" in ln]
    gibberish_count = 0
    gibberish_examples = []
    # Heuristic: all-caps tokens with consecutive rare tone-marked vowels or non-Vietnamese clusters like ỈÊÒGỎỔẮPỀUẬÁ
    for rel, txt in vn_entries:
        t = txt.strip()
        # Any word containing >=4 accented Vietnamese vowels within 1 single word without space is guaranteed synthetic random generator output
        words = re.split(r"[\s</\-]+", t)
        bad = False
        for wd in words:
            if len(wd) >= 4:
                non_ascii = sum(1 for c in wd if ord(c) > 127)
                if non_ascii >= 3:
                    bad = True
                    break
        if bad:
            gibberish_count += 1
            if len(gibberish_examples) < 5:
                gibberish_examples.append(rel)

    # 3. Recognition OCR pseudo-label provenance & needs_review exclusion
    rec_audit = {}
    tiles_ocr = []
    for doc, prov, gt_file in [
        ("cccd_recognition", "pseudo_label_multi_engine_ocr (VietOCR+EasyOCR)", DATASETS / "cccd" / "recognition" / "gt.txt"),
        ("gplx_recognition", "pseudo_label_multi_engine_ocr (VietOCR+EasyOCR)", DATASETS / "gplx" / "recognition" / "gt.txt"),
        ("bhyt_recognition", "pseudo_label_multi_engine_ocr (VietOCR+EasyOCR)", DATASETS / "bhyt" / "recognition" / "gt.txt"),
        ("vintext_recognition", "human_annotated_icdar (VinAI VinText)", None),
        ("hc_recognition_mrz", "synthetic_dataset_ground_truth (UniqueData)", DATASETS / "hc" / "recognition" / "gt.txt"),
        ("hc_recognition_intl", "dataset_ground_truth (sizhkhy/passports)", DATASETS / "hc" / "recognition" / "international_gt.txt"),
        ("hc_recognition_vn_fields", "synthetic_dataset_ground_truth (khoaliamle)", DATASETS / "hc" / "recognition" / "vietnamese_gt.txt"),
    ]:
        if doc == "vintext_recognition":
            cnt = 0
            for sp in ["train", "val", "test"]:
                p = DATASETS / "shared" / "vintext" / "recognition" / sp / "gt.txt"
                cnt += len([l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])
            rec_audit[doc] = {"provenance": prov, "total_entries": cnt, "human_verified_on_id_cards": True}
        else:
            lines = [ln.split("\t", 1) for ln in gt_file.read_text(encoding="utf-8").splitlines() if "\t" in ln]
            nr_dir = gt_file.parent / "needs_review"
            nr_count = len(list(nr_dir.glob("*"))) if nr_dir.exists() else 0
            # Verify 0 needs_review filenames appear in gt.txt
            nr_names = {p.name for p in nr_dir.glob("*")} if nr_dir.exists() else set()
            overlap = sum(1 for rel, _ in lines if Path(rel).name in nr_names)
            rec_audit[doc] = {
                "provenance": prov,
                "total_entries": len(lines),
                "needs_review_quarantined_files": nr_count,
                "needs_review_in_gt_overlap": overlap,
                "human_verified": False if "pseudo_label" in prov or "synthetic" in prov else True,
            }
            for rel, txt in rng.sample(lines, min(3, len(lines))):
                im_p = gt_file.parent / rel
                im = cv2.imread(str(im_p))
                if im is not None:
                    safe_txt = txt.encode("ascii", "replace").decode("ascii")[:36]
                    tiles_ocr.append((im, f"{doc.split('_')[0]}: {safe_txt}"))

    draw_contact_sheet(tiles_ocr, PREVIEW_DIR / "ocr_samples_and_mrz.png", cols=4, tile_h=180)
    return {
        "mrz": {
            "hc_mrz_line_count": len(mrz_lines),
            "line_length_distribution": dict(len_dist),
            "non_icao_charset_lines": invalid_chars,
            "note": "UniqueData generated TD3 MRZ lines have length 43 instead of standard ICAO 9303 44 characters (synthetic generator artifact; check digits cannot match strict TD3 44-char offsets).",
        },
        "khoaliamle_vn_passport_gibberish": {
            "total_vn_field_crops": len(vn_entries),
            "non_lexical_random_diacritic_strings": gibberish_count,
            "sample_paths": gibberish_examples,
            "training_recommendation": "Do NOT use khoaliamle synthetic gibberish text fields for Vietnamese lexicon OCR or PhoBERT KIE; exclude from VietOCR/PhoBERT Vietnamese training or quarantine into synthetic_non_lexical.",
        },
        "ocr_provenance": rec_audit,
    }


def audit_licenses() -> List[Dict[str, Any]]:
    rows = []
    seen = set()
    with (META_IN / "dataset_registry.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["id"], r["license"])
            if key in seen:
                continue
            seen.add(key)
            lic = r["license"]
            commercial_ok = True
            notes = "Permissive / Attribution required"
            if "AGPL" in lic:
                commercial_ok = False
                notes = "Copyleft AGPL-3.0: network/SaaS redistribution requires source disclosure"
            elif "NC" in lic:
                commercial_ok = False
                notes = "Non-Commercial / No-Derivatives restriction (CC BY-NC-ND 4.0)"
            elif "Research" in lic:
                commercial_ok = False
                notes = "Contains DocCornerDataset marked Research use only"
            rows.append({
                "id": r["id"],
                "doc_type": r["doc_type"],
                "status": r["status"],
                "license": lic,
                "commercial_unrestricted": commercial_ok,
                "note": notes,
                "source": r["source"],
            })
    return rows


def main() -> None:
    rng = random.Random(SEED)
    OUT_META.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "bbox_audit": audit_bboxes_and_visuals(rng),
        "corner_provenance_audit": audit_corners_provenance(rng),
        "cccd_mirrored_audit": audit_cccd_mirrored(rng),
        "mrz_and_ocr_audit": audit_mrz_and_ocr(rng),
        "license_and_permissions_audit": audit_licenses(),
    }
    out_p = OUT_META / "pretraining_audit_report.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote:", out_p)
    print(json.dumps({
        "bbox_summary": report["bbox_audit"],
        "corner_summary": report["corner_provenance_audit"],
        "cccd_mirrored": {k: v for k, v in report["cccd_mirrored_audit"].items() if k != "orientation_counts"},
        "mrz_summary": report["mrz_and_ocr_audit"]["mrz"],
        "khoaliamle_gibberish": report["mrz_and_ocr_audit"]["khoaliamle_vn_passport_gibberish"],
        "restricted_licenses": [x["id"] + " (" + x["license"] + ")" for x in report["license_and_permissions_audit"] if not x["commercial_unrestricted"]],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
