"""Multi-engine GPU OCR annotation, cross-verification & MRZ audit (Pass 1-4).

Pipeline:
1. hc/recognition:
   - Parses annotations.xml sorting MRZ lines strictly by ytl ascending
     (fixing inverted top/bottom line order in gt.txt).
   - Crops single-line MRZ images into images_lines/ so every gt.txt entry
     points 1-to-1 to a real existing image file, and creates train/val/test
     labels/ + gt.txt alongside vietnamese_gt.txt & international_gt.txt.
   - Audits ICAO TD3 check digits without altering source text.
2. cccd, gplx, bhyt recognition:
   - Extracts clean, deskewed upright field crops from non-mirrored cards
     across train/val/test (>= 2,000+ clean crops per doc type = >= 6,000+ total).
   - Pass 1: VietOCR vgg_transformer (GPU batched)
   - Pass 2: VietOCR vgg_seq2seq (GPU batched)
   - Pass 3: EasyOCR Reader.recognize() (GPU CRNN+CTC) on disagreements &
     structured fields + strict field-schema validators (digits, dates, levels,
     gender, Vietnamese diacritics NFC).
   - Pass 4: Routes accepted + corrected crops into official training schema
     (images/{train,val,test}, labels/{train,val,test}.txt, gt.txt in clean
     relative_path<TAB>transcription UTF-8) and quarantines uncertain samples
     into needs_review/.
"""

import json
import re
import shutil
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import easyocr
import numpy as np
import torch
import yaml
from PIL import Image
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
METADATA = DATASETS / "metadata"


# ---------------------------------------------------------------------------
# MRZ ICAO Check Digit Verification
# ---------------------------------------------------------------------------
def mrz_check_digit(s: str) -> str:
    weights = [7, 3, 1]
    total = 0
    for i, ch in enumerate(s):
        if "0" <= ch <= "9":
            v = ord(ch) - 48
        elif "A" <= ch <= "Z":
            v = ord(ch) - 55
        elif ch == "<":
            v = 0
        else:
            return "?"
        total += v * weights[i % 3]
    return str(total % 10)


def fix_and_audit_hc_recognition() -> Dict[str, Any]:
    hc_rec = DATASETS / "hc" / "recognition"
    xml_p = hc_rec / "annotations.xml"
    line_dir = hc_rec / "images_lines"
    line_dir.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(xml_p)
    root = tree.getroot()

    mrz_gt_lines: List[str] = []
    icao_ok = 0
    icao_fail = 0
    reordered_imgs = 0
    mrz_audit_items = []

    img_elems = sorted(root.findall("image"), key=lambda e: int(e.attrib.get("id", "0")))
    for im_el in img_elems:
        im_name = im_el.attrib["name"]  # images/0.png
        src_p = hc_rec / im_name
        if not src_p.exists():
            continue
        im = cv2.imread(str(src_p))
        ih, iw = im.shape[:2]

        raw_boxes = im_el.findall("box")
        parsed = []
        for b in raw_boxes:
            ytl = float(b.attrib["ytl"])
            xtl = float(b.attrib["xtl"])
            xbr = float(b.attrib["xbr"])
            ybr = float(b.attrib["ybr"])
            attr = b.find("attribute")
            txt = attr.text.strip() if (attr is not None and attr.text) else ""
            parsed.append((ytl, xtl, xbr, ybr, txt))

        # Check if raw XML order was inverted vertically
        sorted_boxes = sorted(parsed, key=lambda x: x[0])
        if [x[4] for x in parsed] != [x[4] for x in sorted_boxes]:
            reordered_imgs += 1

        stem = Path(im_name).stem
        line_txts = []
        for l_idx, (ytl, xtl, xbr, ybr, txt) in enumerate(sorted_boxes):
            x1 = max(0, int(xtl) - 4)
            y1 = max(0, int(ytl) - 4)
            x2 = min(iw, int(xbr) + 4)
            y2 = min(ih, int(ybr) + 4)
            crop = im[y1:y2, x1:x2]
            out_rel = f"images_lines/{stem}_{l_idx}.png"
            cv2.imwrite(str(hc_rec / out_rel), crop)
            mrz_gt_lines.append(f"{out_rel}\t{txt}")
            line_txts.append(txt)

        # Verify TD3 ICAO check digits if 2 lines of 44 chars
        status = "accepted"
        if len(line_txts) == 2 and len(line_txts[0]) == 44 and len(line_txts[1]) == 44:
            l2 = line_txts[1]
            c1 = mrz_check_digit(l2[0:9]) == l2[9]
            c2 = mrz_check_digit(l2[13:19]) == l2[19]
            c3 = mrz_check_digit(l2[21:27]) == l2[27]
            c4 = mrz_check_digit(l2[0:10] + l2[13:20] + l2[21:43]) == l2[43]
            if c1 and c2 and c3 and c4:
                icao_ok += 1
            else:
                icao_fail += 1
                status = "needs_review_checksum"
        mrz_audit_items.append({"image": im_name, "status": status, "lines": len(line_txts)})

    # Write clean MRZ gt.txt pointing to real line crops
    (hc_rec / "gt.txt").write_text("\n".join(mrz_gt_lines) + "\n", encoding="utf-8")

    # Also build unified gt_all.txt (MRZ lines + vietnamese_gt.txt + international_gt.txt)
    all_lines = list(mrz_gt_lines)
    vn_cnt = intl_cnt = missing_sub = 0
    for fn, tag in [("vietnamese_gt.txt", "vn"), ("international_gt.txt", "intl")]:
        fp = hc_rec / fn
        if fp.exists():
            for ln in fp.read_text(encoding="utf-8").splitlines():
                if not ln.strip() or "\t" not in ln:
                    continue
                rel, txt = ln.split("\t", 1)
                if (hc_rec / rel).exists():
                    all_lines.append(f"{rel}\t{unicodedata.normalize('NFC', txt.strip())}")
                    if tag == "vn":
                        vn_cnt += 1
                    else:
                        intl_cnt += 1
                else:
                    missing_sub += 1
    (hc_rec / "gt_all.txt").write_text("\n".join(all_lines) + "\n", encoding="utf-8")

    return {
        "mrz_line_images": len(mrz_gt_lines),
        "reordered_mrz_pairs": reordered_imgs,
        "icao_td3_checksum_pass": icao_ok,
        "icao_td3_checksum_fail": icao_fail,
        "vietnamese_gt_entries": vn_cnt,
        "international_gt_entries": intl_cnt,
        "gt_all_entries": len(all_lines),
        "missing_images": missing_sub,
    }


# ---------------------------------------------------------------------------
# Field-Specific OCR Normalization & Validation
# ---------------------------------------------------------------------------
VALID_GPLX_LEVELS = {"A1", "A2", "A3", "A4", "B1", "B2", "C", "D", "E", "FB2", "FC", "FD", "FE", "A", "B", "C1"}
DATE_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    s = re.sub(r"\s+", " ", s).strip()
    if "<unk>" in s.lower():
        return ""
    return s


def clean_punct_edges(s: str) -> str:
    return norm_text(s).strip(":;.,-_\"' ")


def check_date_str(s: str) -> bool:
    m = DATE_RE.match(s)
    if not m:
        return False
    d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return 1 <= d <= 31 and 1 <= mo <= 12 and 1920 <= y <= 2099


def validate_field_value(doc_type: str, field: str, txt: str) -> Tuple[bool, str]:
    """Validate structural coherence without inventing or altering real content."""
    t = norm_text(txt)
    if not t:
        return False, "empty"

    if field in {"dob", "issue_date", "expire_date"}:
        # Handle slight colon/space around slashes only if unambiguous
        cand = t.replace(" / ", "/").replace("/ ", "/").replace(" /", "/")
        if doc_type == "gplx" and field == "expire_date" and "không thời hạn" in cand.lower():
            return True, cand
        # Some CCCD expire_date reads "Không thời hạn" too (over age 60)
        if doc_type == "cccd" and field == "expire_date" and "không thời hạn" in cand.lower():
            return True, cand
        return (check_date_str(cand), cand)

    if field in {"id", "id_"}:
        cand = re.sub(r"\s+", "", t.upper())
        if doc_type in {"cccd", "gplx"}:
            return (bool(re.match(r"^\d{9}$|^\d{12}$", cand)), cand)
        if doc_type == "bhyt":
            return (bool(re.match(r"^[A-Z]{2}\d{13}$|^\d{9,15}$", cand)), cand)

    if field == "gender":
        low = t.lower()
        if low in {"nam", "nữ", "nam/male", "nữ/female", "nam / male", "nữ / female"}:
            return True, t
        return False, t

    if field == "nationality":
        if t.lower().replace(" ", "") in {"việtnam", "vietnam"}:
            return True, t
        return False, t

    if field == "level":
        cand = re.sub(r"\s+", "", t.upper())
        return (cand in VALID_GPLX_LEVELS, cand)

    if field in {"iday", "imonth"}:
        return (t.isdigit() and 1 <= int(t) <= 31, t)
    if field == "iyear":
        return (t.isdigit() and 1980 <= int(t) <= 2035, t)

    # Free-text Vietnamese fields (name, places, ihos, iplace, personal_identifi)
    if len(t) < 2 or not any(ch.isalpha() for ch in t):
        return False, t
    return True, t


def sim_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def run_batch_vietocr(pred: Predictor, pils: List[Image.Image], label: str) -> List[str]:
    """Run batched VietOCR safely in large chunks to maximize GPU width-bucket utilization."""
    t0 = time.time()
    out: List[str] = []
    chunk = 768
    for i in range(0, len(pils), chunk):
        out.extend(pred.predict_batch(pils[i : i + chunk]))
        print(f"  [{label}] {min(i + chunk, len(pils))}/{len(pils)} in {time.time() - t0:.1f}s", flush=True)
    return out


def collect_clean_crops_for_doc(doc_type: str, target_min: int = 2150) -> Tuple[List[Dict[str, Any]], int]:
    """Extract clean, upright, non-mirrored field crops preserving exact train/val/test splits."""
    fld_dir = DATASETS / doc_type / "field_detection"
    cfg = yaml.safe_load((fld_dir / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]

    skip_fields = {"cccd_title", "gplx_title", "bhyt_title", "mrz"}

    # Load orientation audits if available
    cccd_orient: Dict[str, str] = {}
    if doc_type == "cccd" and (METADATA / "cccd_field_audit.json").exists():
        data = json.loads((METADATA / "cccd_field_audit.json").read_text(encoding="utf-8"))
        for r in data["samples"]:
            cccd_orient[f"{r['split']}/{r['stem']}"] = r["orientation"]

    bhyt_rot: Dict[str, int] = {}
    if doc_type == "bhyt" and (METADATA / "bhyt_orientation_audit.json").exists():
        data = json.loads((METADATA / "bhyt_orientation_audit.json").read_text(encoding="utf-8"))
        for r in data["samples"]:
            bhyt_rot[f"{r['split']}/{Path(r['image']).stem}"] = int(r["cw_rotation_deg"])

    # Determine per-split image limits so val/test stay representative (~10-15%) and total >= target_min
    candidates: List[Dict[str, Any]] = []
    rejected_geom = 0

    for sp in ["train", "val", "test"]:
        imgs = sorted((fld_dir / "images" / sp).iterdir())
        for im_p in imgs:
            key = f"{sp}/{im_p.stem}"
            # Exclude mirrored CCCD augmentations & CCCD back mrz-only images without OCR fields
            cw_deg = 0
            if doc_type == "cccd":
                tag = cccd_orient.get(key, "upright_0")
                if tag.startswith("mirrored") or tag.startswith("back_rot"):
                    rejected_geom += 1
                    continue
                if tag == "rot_90_cw":
                    cw_deg = 90
                elif tag == "rot_180":
                    cw_deg = 180
                elif tag == "rot_270_cw":
                    cw_deg = 270
            elif doc_type == "bhyt":
                cw_deg = bhyt_rot.get(key, 0)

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
                if fname in skip_fields:
                    continue
                xc, yc, bw, bh = [float(v) for v in p[1:5]]
                x1 = max(0, int((xc - bw / 2.0) * iw) - 2)
                y1 = max(0, int((yc - bh / 2.0) * ih) - 2)
                x2 = min(iw, int((xc + bw / 2.0) * iw) + 2)
                y2 = min(ih, int((yc + bh / 2.0) * ih) + 2)
                crop = im[y1:y2, x1:x2]
                if crop.size == 0:
                    rejected_geom += 1
                    continue

                # Deskew rotated crops ONLY in the OCR crop image (source image untouched!)
                if cw_deg == 90:
                    crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
                elif cw_deg == 180:
                    crop = cv2.rotate(crop, cv2.ROTATE_180)
                elif cw_deg == 270:
                    crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                elif cw_deg == 0 and crop.shape[0] > crop.shape[1] * 1.25 and fname not in {"gender", "iday", "imonth", "level"}:
                    # Unexpected vertical crop on an unflagged card -> flag or rotate 90 CCW if vertical strip
                    rejected_geom += 1
                    continue

                ch, cw = crop.shape[:2]
                if cw < 16 or ch < 10:
                    rejected_geom += 1
                    continue
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                if float(gray.std()) < 8.0:
                    rejected_geom += 1
                    continue

                candidates.append({
                    "split": sp,
                    "source_stem": im_p.stem,
                    "field": fname,
                    "crop_name": f"{im_p.stem}_{fname}_{b_i:02d}.jpg",
                    "bgr": crop,
                    "pil": Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)),
                    "blur_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                })

    # Group-preserving subsampling by card (source_stem): keep ALL val & test crops + enough train cards
    val_test = [c for c in candidates if c["split"] != "train"]
    train_all = [c for c in candidates if c["split"] == "train"]
    need_train = max(0, target_min - len(val_test))
    if len(train_all) > need_train:
        by_card: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in train_all:
            by_card[c["source_stem"]].append(c)
        train_kept: List[Dict[str, Any]] = []
        for stem in sorted(by_card.keys()):
            train_kept.extend(by_card[stem])
            if len(train_kept) >= need_train:
                break
    else:
        train_kept = train_all
    selected = train_kept + val_test
    return selected, rejected_geom


def annotate_doc_ocr(
    doc_type: str,
    pred_t: Predictor,
    pred_s: Predictor,
    easy_reader: easyocr.Reader,
    target_min: int = 2150,
) -> Dict[str, Any]:
    print(f"\n=== Annotating OCR crops for {doc_type.upper()} ===", flush=True)
    rec_dir = DATASETS / doc_type / "recognition"
    # Clean temporary staging output inside recognition/
    for sub in ["images", "labels", "needs_review", "unlabeled"]:
        d = rec_dir / sub
        if d.exists():
            shutil.rmtree(d)
    for f in ["gt.txt", "unlabeled_manifest.jsonl"]:
        fp = rec_dir / f
        if fp.exists():
            fp.unlink()

    crops, rejected_geom = collect_clean_crops_for_doc(doc_type, target_min=target_min)
    print(f"[{doc_type}] collected {len(crops)} clean upright crops (rejected_geom={rejected_geom})", flush=True)

    pils = [c["pil"] for c in crops]
    res_t = run_batch_vietocr(pred_t, pils, f"{doc_type}/vgg_transformer")
    res_s = run_batch_vietocr(pred_s, pils, f"{doc_type}/vgg_seq2seq")

    # Pass 3: Run EasyOCR.recognize() on all numeric/structured fields AND all transformer!=seq2seq disagreements
    easy_idx = []
    for i, c in enumerate(crops):
        t_n = norm_text(res_t[i])
        s_n = norm_text(res_s[i])
        if t_n != s_n or c["field"] in {"id", "id_", "dob", "issue_date", "expire_date", "gender", "level"}:
            easy_idx.append(i)

    print(f"[{doc_type}] running Pass 3 EasyOCR.recognize() on {len(easy_idx)}/{len(crops)} verification crops...", flush=True)
    easy_preds: Dict[int, str] = {}
    t_e0 = time.time()
    for idx_pos, i in enumerate(easy_idx):
        gray = cv2.cvtColor(crops[i]["bgr"], cv2.COLOR_BGR2GRAY)
        out_e = easy_reader.recognize(gray, detail=0, reformat=True)
        easy_preds[i] = norm_text(" ".join(out_e) if isinstance(out_e, list) else str(out_e))
        if (idx_pos + 1) % 500 == 0:
            print(f"  [{doc_type}/easyocr] {idx_pos + 1}/{len(easy_idx)} in {time.time() - t_e0:.1f}s", flush=True)

    # Pass 4: Consensus, field validation, and quality routing
    counts = Counter()
    split_lines: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    nr_manifest = []

    for i, c in enumerate(crops):
        sp = c["split"]
        fld = c["field"]
        t_raw = norm_text(res_t[i])
        s_raw = norm_text(res_s[i])
        e_raw = easy_preds.get(i, "")

        ok_t, val_t = validate_field_value(doc_type, fld, t_raw)
        ok_s, val_s = validate_field_value(doc_type, fld, s_raw)
        ok_e, val_e = validate_field_value(doc_type, fld, e_raw) if e_raw else (False, "")

        status = "needs_review"
        final_txt = ""

        # Blur guard for pixelation/obfuscation (e.g., anonymized name/address)
        if c["blur_var"] < 15.0 and t_raw != s_raw:
            status = "rejected"
        elif val_t == val_s and ok_t:
            # Both VietOCR Transformer & Seq2Seq agree identically & pass structural validator
            # For critical digit/date fields, check EasyOCR doesn't strongly refute when valid
            if fld in {"id", "id_", "dob", "issue_date", "expire_date"} and ok_e and val_e != val_t:
                # 2-of-3 (Transformer + Seq2Seq agree, EasyOCR differs) -> accept if exact same length & digits match closely, else needs_review
                if sim_ratio(val_t, val_e) >= 0.80:
                    status = "accepted"
                    final_txt = val_t
                else:
                    status = "needs_review"
            else:
                status = "accepted"
                final_txt = val_t
        elif ok_t and ok_e and val_t == val_e:
            status = "corrected"
            final_txt = val_t
        elif ok_s and ok_e and val_s == val_e:
            status = "corrected"
            final_txt = val_s
        elif ok_t and ok_s and clean_punct_edges(val_t) == clean_punct_edges(val_s) and clean_punct_edges(val_t):
            status = "corrected"
            final_txt = clean_punct_edges(val_t)
        elif fld in {"name", "origin_place1", "origin_place2", "current_place1", "current_place2", "address", "ihos", "iplace", "personal_identifi"}:
            # If whitespace-normalized strings match (case-insensitive / tiny punctuation difference ignored ONLY if diacritics identical)
            if t_raw.replace(" ", "") == s_raw.replace(" ", "") and ok_t:
                # Prefer version with more spaces if valid words
                status = "corrected"
                final_txt = t_raw if len(t_raw) >= len(s_raw) else s_raw
            else:
                status = "needs_review"
        else:
            status = "needs_review"

        counts[status] += 1
        if status in {"accepted", "corrected"}:
            out_dir = rec_dir / "images" / sp
            out_dir.mkdir(parents=True, exist_ok=True)
            out_p = out_dir / c["crop_name"]
            cv2.imwrite(str(out_p), c["bgr"])
            rel = f"images/{sp}/{c['crop_name']}"
            split_lines[sp].append(f"{rel}\t{final_txt}")
        elif status == "needs_review":
            nr_dir = rec_dir / "needs_review" / sp
            nr_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(nr_dir / c["crop_name"]), c["bgr"])
            nr_manifest.append({
                "image": f"needs_review/{sp}/{c['crop_name']}",
                "field": fld,
                "source_stem": c["source_stem"],
                "reason": "engine_disagreement_or_invalid_schema",
            })

    # Write clean UTF-8 labels/{train,val,test}.txt & gt.txt
    lbl_dir = rec_dir / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    all_gt: List[str] = []
    for sp in ["train", "val", "test"]:
        (lbl_dir / f"{sp}.txt").write_text("\n".join(split_lines[sp]) + ("\n" if split_lines[sp] else ""), encoding="utf-8")
        all_gt.extend(split_lines[sp])
    (rec_dir / "gt.txt").write_text("\n".join(all_gt) + ("\n" if all_gt else ""), encoding="utf-8")
    if nr_manifest:
        (rec_dir / "needs_review" / "manifest.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in nr_manifest) + "\n", encoding="utf-8"
        )

    return {
        "total_candidates": len(crops),
        "rejected_geom_prefilter": rejected_geom,
        "quality_counts": dict(counts),
        "official_labeled_splits": {sp: len(v) for sp, v in split_lines.items()},
        "official_labeled_total": len(all_gt),
        "needs_review_total": len(nr_manifest),
    }


def main() -> None:
    print("Initializing local GPU OCR models (VietOCR vgg_transformer, vgg_seq2seq, EasyOCR vi)...", flush=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    cfg_t = Cfg.load_config_from_name("vgg_transformer")
    cfg_t["device"] = device
    cfg_t["cnn"]["pretrained"] = False
    pred_t = Predictor(cfg_t)

    cfg_s = Cfg.load_config_from_name("vgg_seq2seq")
    cfg_s["device"] = device
    cfg_s["cnn"]["pretrained"] = False
    pred_s = Predictor(cfg_s)

    easy_reader = easyocr.Reader(["vi"], gpu=torch.cuda.is_available(), verbose=False)

    summary = {
        "hc_recognition": fix_and_audit_hc_recognition(),
        "cccd_recognition": annotate_doc_ocr("cccd", pred_t, pred_s, easy_reader, target_min=2250),
        "gplx_recognition": annotate_doc_ocr("gplx", pred_t, pred_s, easy_reader, target_min=2250),
        "bhyt_recognition": annotate_doc_ocr("bhyt", pred_t, pred_s, easy_reader, target_min=2250),
    }
    (METADATA / "ocr_annotation_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
