"""Generate explicitly watermarked synthetic Vietnamese ID research mockup datasets.

Covers missing classes and tasks without using any real personal data (PII):
- Document Detection (YOLO11), Classification (ImageFolder), Segmentation (YOLO-seg),
  and Corner Detection (YOLO-pose: top_left, top_right, bottom_right, bottom_left)
  for: cccd_back, cancuoc_front, cancuoc_back, cmnd_front, cmnd_back,
       gplx_front, gplx_back, passport_info_page.
- Synthetic BIO NER (JSONL) for missing schemas: cancuoc, cmnd, passport (with MRZ).
- Independent End-to-End Evaluation test set covering all 9 classes (45 samples).

Every generated document image carries a clear visible watermark:
"MAU NGHIEN CUU / KHONG CO GIA TRI PHAP LY"
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RAW_SYN = ROOT / "datasets" / "raw" / "synthetic_vn_docs"
PROC = ROOT / "datasets" / "processed"
E2E_DIR = ROOT / "datasets" / "evaluation" / "end_to_end"

UNIFIED_CLASSES = [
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

TARGET_GEN_CLASSES = [
    "cccd_back",
    "cancuoc_front",
    "cancuoc_back",
    "cmnd_front",
    "cmnd_back",
    "gplx_front",
    "gplx_back",
    "passport_info_page",
]

SURNAMES = ["NGUYEN", "TRAN", "LE", "PHAM", "HOANG", "VU", "VO", "DANG", "BUI", "DO"]
MIDNAMES = ["VAN", "THI", "MINH", "DUC", "ANH", "QUOC", "GIA", "NGOC"]
GIVENNAMES = ["AN", "BINH", "CHI", "DUNG", "HA", "KHANH", "LINH", "NAM", "PHUC", "TRANG"]
PROVINCES = ["HA NOI", "TP HO CHI MINH", "DA NANG", "HAI PHONG", "HUNG YEN", "CAN THO", "NGHE AN"]
STREETS = ["12 DUONG MAU", "45 PHO GIA LAP", "88 DUONG NGHIEN CUU", "09 NGO THU NGHIEM"]
GPLX_CLASSES = ["A1", "A2", "B1", "B2", "C"]


def load_font(size: int) -> ImageFont.ImageFont:
    for candidate in [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
    ]:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def icao_checksum(value: str) -> str:
    weights = [7, 3, 1]
    total = 0
    for idx, ch in enumerate(value):
        if ch.isdigit():
            val = int(ch)
        elif "A" <= ch <= "Z":
            val = ord(ch) - ord("A") + 10
        else:
            val = 0
        total += val * weights[idx % 3]
    return str(total % 10)


def random_person(rng: random.Random) -> Dict[str, str]:
    full_name = f"{rng.choice(SURNAMES)} {rng.choice(MIDNAMES)} {rng.choice(GIVENNAMES)}"
    year = rng.randint(1965, 2004)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    dob = f"{day:02d}/{month:02d}/{year}"
    dob_mrz = f"{year % 100:02d}{month:02d}{day:02d}"
    issue_y = rng.randint(2021, 2025)
    exp_y = issue_y + 10
    issue_date = f"{day:02d}/{month:02d}/{issue_y}"
    expiry_date = f"{day:02d}/{month:02d}/{exp_y}"
    exp_mrz = f"{exp_y % 100:02d}{month:02d}{day:02d}"
    sex = rng.choice(["NAM", "NU"])
    sex_mrz = "M" if sex == "NAM" else "F"
    prov = rng.choice(PROVINCES)
    addr = f"{rng.choice(STREETS)}, {prov}"
    # Distinct synthetic IDs clearly in test range 000999XXXXXX
    id_12 = f"000999{rng.randint(100000, 999999)}"
    cmnd_9 = f"999{rng.randint(100000, 999999)}"
    pass_no = f"X{rng.randint(9000000, 9999999)}"
    gplx_no = f"790999{rng.randint(100000, 999999)}"
    gplx_cls = rng.choice(GPLX_CLASSES)

    name_mrz = full_name.replace(" ", "<")
    line1 = f"P<VNM{name_mrz}".ljust(44, "<")[:44]
    p_chk = icao_checksum(pass_no + "<")
    dob_chk = icao_checksum(dob_mrz)
    exp_chk = icao_checksum(exp_mrz)
    personal = id_12.ljust(14, "<")
    pers_chk = icao_checksum(personal)
    core = f"{pass_no}<{p_chk}VNM{dob_mrz}{dob_chk}{sex_mrz}{exp_mrz}{exp_chk}{personal}{pers_chk}"
    comp_chk = icao_checksum(f"{pass_no}<{p_chk}{dob_mrz}{dob_chk}{exp_mrz}{exp_chk}{personal}{pers_chk}")
    line2 = f"{core}{comp_chk}"[:44]

    return {
        "full_name": full_name,
        "date_of_birth": dob,
        "sex": sex,
        "nationality": "VIET NAM",
        "place_of_origin": prov,
        "place_of_residence": addr,
        "issue_date": issue_date,
        "expiry_date": expiry_date,
        "id_number_12": id_12,
        "cmnd_9": cmnd_9,
        "passport_no": pass_no,
        "gplx_no": gplx_no,
        "gplx_class": gplx_cls,
        "mrz_line1": line1,
        "mrz_line2": line2,
    }


def render_card_template(doc_class: str, person: Dict[str, str], rng: random.Random) -> Tuple[np.ndarray, Dict[str, object]]:
    """Render a clearly watermarked synthetic mockup document card."""
    if doc_class == "passport_info_page":
        w, h = 640, 440
        bg_color = (232, 238, 245)
    elif doc_class.startswith("cmnd"):
        w, h = 640, 400
        bg_color = (224, 240, 224)
    elif doc_class.startswith("gplx"):
        w, h = 640, 400
        bg_color = (248, 239, 210)
    elif doc_class.startswith("cancuoc"):
        w, h = 640, 400
        bg_color = (232, 242, 250)
    else:
        w, h = 640, 400
        bg_color = (236, 244, 248)

    pil = Image.new("RGB", (w, h), bg_color)
    draw = ImageDraw.Draw(pil)
    f_title = load_font(20)
    f_sub = load_font(15)
    f_val = load_font(16)
    f_mrz = load_font(15)
    f_wm = load_font(22)

    # Outer border
    draw.rectangle([4, 4, w - 5, h - 5], outline=(60, 80, 110), width=3)

    # Avatar placeholder on front/passport
    if doc_class.endswith("_front") or doc_class == "passport_info_page":
        draw.rectangle([28, 105, 165, 290], fill=(200, 210, 225), outline=(90, 100, 120), width=2)
        draw.ellipse([68, 130, 126, 188], fill=(140, 155, 175))
        draw.rectangle([52, 198, 142, 275], fill=(140, 155, 175))

    fields_used: Dict[str, object] = {}
    if doc_class == "cccd_front":
        draw.text((170, 20), "CAN CUOC CONG DAN (MAU)", fill=(160, 20, 20), font=f_title)
        rows = [
            ("So / No:", person["id_number_12"]),
            ("Ho ten:", person["full_name"]),
            ("Ngay sinh:", person["date_of_birth"]),
            ("Gioi tinh:", person["sex"]),
            ("Quoc tich:", person["nationality"]),
            ("Que quan:", person["place_of_origin"]),
            ("Noi thuong tru:", person["place_of_residence"]),
            ("Co gia tri den:", person["expiry_date"]),
        ]
        for i, (k, v) in enumerate(rows):
            draw.text((185, 70 + i * 36), f"{k} {v}", fill=(20, 20, 30), font=f_val)
        fields_used = {
            "id_number": person["id_number_12"],
            "full_name": person["full_name"],
            "date_of_birth": person["date_of_birth"],
            "sex": person["sex"],
            "nationality": person["nationality"],
            "place_of_origin": person["place_of_origin"],
            "place_of_residence": person["place_of_residence"],
            "expiry_date": person["expiry_date"],
        }
    elif doc_class == "cccd_back":
        draw.text((170, 22), "CAN CUOC CONG DAN - MAT SAU (MAU)", fill=(30, 50, 120), font=f_title)
        draw.text((35, 80), f"Dac diem nhan dang: NOT RUOI MAU", fill=(20, 20, 30), font=f_val)
        draw.text((35, 125), f"Ngay cap: {person['issue_date']}", fill=(20, 20, 30), font=f_val)
        draw.rectangle([40, 180, 170, 260], fill=(180, 150, 80), outline=(80, 60, 20), width=2)
        draw.text((65, 210), "CHIP MAU", fill=(40, 30, 10), font=f_sub)
        mrz_td1_1 = f"IDVNM{person['id_number_12']}<<<<<<<<<<<<<".ljust(30, "<")[:30]
        mrz_td1_2 = f"9001010M3001010VNM<<<<<<<<<<<0"
        mrz_td1_3 = person["full_name"].replace(" ", "<").ljust(30, "<")[:30]
        draw.text((35, 290), mrz_td1_1, fill=(10, 10, 10), font=f_mrz)
        draw.text((35, 315), mrz_td1_2, fill=(10, 10, 10), font=f_mrz)
        draw.text((35, 340), mrz_td1_3, fill=(10, 10, 10), font=f_mrz)
        fields_used = {"issue_date": person["issue_date"], "mrz_lines": [mrz_td1_1, mrz_td1_2, mrz_td1_3]}
    elif doc_class == "cancuoc_front":
        draw.text((190, 20), "THE CAN CUOC (MAU MOI)", fill=(160, 20, 20), font=f_title)
        rows = [
            ("So dinh danh:", person["id_number_12"]),
            ("Ho ten:", person["full_name"]),
            ("Ngay sinh:", person["date_of_birth"]),
            ("Gioi tinh:", person["sex"]),
            ("Quoc tich:", person["nationality"]),
        ]
        for i, (k, v) in enumerate(rows):
            draw.text((185, 85 + i * 48), f"{k} {v}", fill=(20, 20, 30), font=f_val)
        fields_used = {
            "id_number": person["id_number_12"],
            "full_name": person["full_name"],
            "date_of_birth": person["date_of_birth"],
            "sex": person["sex"],
            "nationality": person["nationality"],
        }
    elif doc_class == "cancuoc_back":
        draw.text((160, 22), "THE CAN CUOC - MAT SAU (MAU)", fill=(30, 60, 120), font=f_title)
        draw.text((35, 85), f"Noi cu tru: {person['place_of_residence']}", fill=(20, 20, 30), font=f_val)
        draw.text((35, 130), f"Noi dang ky khai sinh: {person['place_of_origin']}", fill=(20, 20, 30), font=f_val)
        draw.text((35, 175), f"Ngay cap: {person['issue_date']} | Den: {person['expiry_date']}", fill=(20, 20, 30), font=f_val)
        m1 = f"IDVNM{person['id_number_12']}<<<<<<<<<<<<<".ljust(30, "<")[:30]
        m2 = f"9505050F3505050VNM<<<<<<<<<<<0"
        draw.text((35, 290), m1, fill=(10, 10, 10), font=f_mrz)
        draw.text((35, 320), m2, fill=(10, 10, 10), font=f_mrz)
        fields_used = {
            "place_of_residence": person["place_of_residence"],
            "place_of_origin": person["place_of_origin"],
            "issue_date": person["issue_date"],
            "expiry_date": person["expiry_date"],
            "mrz_lines": [m1, m2],
        }
    elif doc_class == "cmnd_front":
        draw.text((150, 20), "CHUNG MINH NHAN DAN (MAU)", fill=(160, 20, 20), font=f_title)
        rows = [
            ("So CMND:", person["cmnd_9"]),
            ("Ho ten:", person["full_name"]),
            ("Sinh ngay:", person["date_of_birth"]),
            ("Nguyen quan:", person["place_of_origin"]),
            ("DKHK thuong tru:", person["place_of_residence"]),
        ]
        for i, (k, v) in enumerate(rows):
            draw.text((185, 80 + i * 50), f"{k} {v}", fill=(20, 20, 30), font=f_val)
        fields_used = {
            "id_number": person["cmnd_9"],
            "full_name": person["full_name"],
            "date_of_birth": person["date_of_birth"],
            "place_of_origin": person["place_of_origin"],
            "place_of_residence": person["place_of_residence"],
        }
    elif doc_class == "cmnd_back":
        draw.text((140, 22), "CHUNG MINH NHAN DAN - MAT SAU", fill=(20, 80, 40), font=f_title)
        draw.rectangle([40, 90, 240, 260], outline=(80, 100, 80), width=2)
        draw.text((75, 165), "VAN TAY MAU", fill=(60, 80, 60), font=f_sub)
        draw.text((270, 110), "Dac diem: KHONG CO", fill=(20, 20, 30), font=f_val)
        draw.text((270, 160), f"Ngay cap: {person['issue_date']}", fill=(20, 20, 30), font=f_val)
        draw.text((270, 210), f"Noi cap: CA {person['place_of_origin']}", fill=(20, 20, 30), font=f_val)
        fields_used = {"issue_date": person["issue_date"]}
    elif doc_class == "gplx_front":
        draw.text((160, 20), "GIAY PHEP LAI XE (MAU)", fill=(170, 30, 30), font=f_title)
        rows = [
            ("So/No:", person["gplx_no"]),
            ("Ho ten:", person["full_name"]),
            ("Ngay sinh:", person["date_of_birth"]),
            ("Quoc tich:", person["nationality"]),
            ("Noi cu tru:", person["place_of_residence"]),
            ("Hang/Class:", person["gplx_class"]),
            ("Co gia tri den:", person["expiry_date"]),
        ]
        for i, (k, v) in enumerate(rows):
            draw.text((185, 68 + i * 42), f"{k} {v}", fill=(20, 20, 30), font=f_val)
        fields_used = {
            "id_number": person["gplx_no"],
            "full_name": person["full_name"],
            "date_of_birth": person["date_of_birth"],
            "nationality": person["nationality"],
            "place_of_residence": person["place_of_residence"],
            "license_class": person["gplx_class"],
            "expiry_date": person["expiry_date"],
        }
    elif doc_class == "gplx_back":
        draw.text((150, 22), "GIAY PHEP LAI XE - MAT SAU", fill=(120, 70, 20), font=f_title)
        draw.text((40, 95), f"Hang: {person['gplx_class']} - Xe mo to / o to (MAU)", fill=(20, 20, 30), font=f_val)
        draw.text((40, 150), f"Ngay trung tuyen: {person['issue_date']}", fill=(20, 20, 30), font=f_val)
        draw.text((40, 205), "Co quan cap: SO GTVT MAU", fill=(20, 20, 30), font=f_val)
        fields_used = {"license_class": person["gplx_class"], "issue_date": person["issue_date"]}
    else:  # passport_info_page
        draw.text((170, 18), "HO CHIEU / PASSPORT (MAU)", fill=(20, 50, 120), font=f_title)
        rows = [
            ("So ho chieu:", person["passport_no"]),
            ("Ho va ten:", person["full_name"]),
            ("Quoc tich:", person["nationality"]),
            ("Ngay sinh:", person["date_of_birth"]),
            ("Gioi tinh:", person["sex"]),
            ("Noi sinh:", person["place_of_origin"]),
            ("Ngay cap:", person["issue_date"]),
            ("Co gia tri den:", person["expiry_date"]),
        ]
        for i, (k, v) in enumerate(rows):
            draw.text((185, 60 + i * 34), f"{k} {v}", fill=(20, 20, 30), font=f_val)
        draw.rectangle([16, 350, w - 16, h - 18], fill=(245, 245, 245), outline=(180, 180, 180))
        draw.text((24, 362), person["mrz_line1"], fill=(10, 10, 10), font=f_mrz)
        draw.text((24, 392), person["mrz_line2"], fill=(10, 10, 10), font=f_mrz)
        fields_used = {
            "id_number": person["passport_no"],
            "full_name": person["full_name"],
            "nationality": person["nationality"],
            "date_of_birth": person["date_of_birth"],
            "sex": person["sex"],
            "place_of_origin": person["place_of_origin"],
            "issue_date": person["issue_date"],
            "expiry_date": person["expiry_date"],
            "mrz_lines": [person["mrz_line1"], person["mrz_line2"]],
        }

    # Explicit mandatory watermark
    draw.text((30, h // 2 - 20), "MAU NGHIEN CUU - KHONG CO GIA TRI PHAP LY", fill=(200, 35, 35), font=f_wm)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR), fields_used


def place_on_background(card_bgr: np.ndarray, rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    """Warp card onto a 960x720 synthetic background and return image + 4 ordered corners."""
    bg_h, bg_w = 720, 960
    base_val = rng.randint(45, 210)
    bg = np.full((bg_h, bg_w, 3), base_val, dtype=np.uint8)
    noise = rng.randint(8, 22)
    np_rng = np.random.default_rng(rng.randint(0, 1_000_000))
    bg = np.clip(bg.astype(np.int16) + np_rng.integers(-noise, noise + 1, bg.shape), 0, 255).astype(np.uint8)

    ch, cw = card_bgr.shape[:2]
    src_pts = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], dtype=np.float32)

    scale = rng.uniform(0.65, 0.95)
    tw, th = cw * scale, ch * scale
    cx = rng.uniform(tw * 0.55 + 25, bg_w - tw * 0.55 - 25)
    cy = rng.uniform(th * 0.55 + 25, bg_h - th * 0.55 - 25)
    angle = np.deg2rad(rng.uniform(-14.0, 14.0))

    base_corners = np.array([[-tw / 2, -th / 2], [tw / 2, -th / 2], [tw / 2, th / 2], [-tw / 2, th / 2]], dtype=np.float32)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
    dst_pts = (base_corners @ rot.T) + np.array([cx, cy], dtype=np.float32)
    # Mild perspective perturbation
    jitter = np_rng.uniform(-14.0, 14.0, size=(4, 2)).astype(np.float32)
    dst_pts = dst_pts + jitter
    dst_pts[:, 0] = np.clip(dst_pts[:, 0], 10, bg_w - 10)
    dst_pts[:, 1] = np.clip(dst_pts[:, 1], 10, bg_h - 10)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(card_bgr, M, (bg_w, bg_h))
    mask = np.zeros((bg_h, bg_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)
    out = bg.copy()
    out[mask > 0] = warped[mask > 0]

    # Brightness + optional mild blur
    alpha = rng.uniform(0.85, 1.15)
    beta = rng.uniform(-15, 15)
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out, dst_pts


def write_yolo_datasets(rng: random.Random) -> dict:
    det_root = PROC / "document_detection" / "synthetic_vn_docs"
    cls_root = PROC / "document_classification" / "synthetic_vn_docs"
    seg_root = PROC / "document_segmentation" / "synthetic_vn_docs"
    pose_root = PROC / "corner_detection" / "synthetic_vn_docs"
    RAW_SYN.mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "valid": 0, "test": 0}
    meta_records = []

    for doc_cls in TARGET_GEN_CLASSES:
        cls_id = UNIFIED_CLASSES.index(doc_cls)
        for idx in range(30):
            sp = "train" if idx < 18 else ("valid" if idx < 24 else "test")
            counts[sp] += 1
            person = random_person(rng)
            card, fields = render_card_template(doc_cls, person, rng)
            img, corners = place_on_background(card, rng)
            h, w = img.shape[:2]
            fname = f"{doc_cls}_{idx:03d}.jpg"

            raw_im_dir = RAW_SYN / "images" / sp
            raw_im_dir.mkdir(parents=True, exist_ok=True)
            raw_im_path = raw_im_dir / fname
            cv2.imwrite(str(raw_im_path), img)

            xmin, ymin = float(corners[:, 0].min()), float(corners[:, 1].min())
            xmax, ymax = float(corners[:, 0].max()), float(corners[:, 1].max())
            xc = ((xmin + xmax) / 2.0) / w
            yc = ((ymin + ymax) / 2.0) / h
            bw = (xmax - xmin) / w
            bh = (ymax - ymin) / h

            # 1. Detection (9 unified classes)
            for root_dir, lbl_line in [
                (det_root, f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n"),
                (seg_root, "0 " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in corners) + "\n"),
                (pose_root, f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} " + " ".join(f"{x / w:.6f} {y / h:.6f} 2" for x, y in corners) + "\n"),
            ]:
                im_dir = root_dir / sp / "images"
                lb_dir = root_dir / sp / "labels"
                im_dir.mkdir(parents=True, exist_ok=True)
                lb_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(im_dir / fname), img)
                (lb_dir / f"{Path(fname).stem}.txt").write_text(lbl_line, encoding="utf-8")

            # 2. Classification ImageFolder
            cls_im_dir = cls_root / sp / doc_cls
            cls_im_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(cls_im_dir / fname), img)

            meta_records.append(
                {
                    "id": Path(fname).stem,
                    "split": sp,
                    "document_class": doc_cls,
                    "class_id": cls_id,
                    "corners_xy": [[round(float(x), 2), round(float(y), 2)] for x, y in corners],
                    "fields": fields,
                    "watermark": "MAU NGHIEN CUU - KHONG CO GIA TRI PHAP LY",
                }
            )

    (RAW_SYN / "metadata.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in meta_records) + "\n", encoding="utf-8"
    )
    (RAW_SYN / "README.md").write_text(
        "# Synthetic Vietnamese Document Mockups\n\nAll images are clearly watermarked research mockups with fictional values and MIT license.\n",
        encoding="utf-8",
    )

    for root_dir, nc, names, extra in [
        (det_root, len(UNIFIED_CLASSES), UNIFIED_CLASSES, {}),
        (seg_root, 1, ["id_document"], {}),
        (pose_root, 1, ["id_document"], {"kpt_shape": [4, 3], "flip_idx": [1, 0, 3, 2]}),
    ]:
        cfg = {"path": str(root_dir).replace("\\", "/"), "train": "train/images", "val": "valid/images", "test": "test/images", "nc": nc, "names": names, **extra}
        (root_dir / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    return {"counts": counts, "total": sum(counts.values())}


def build_synthetic_ner(rng: random.Random) -> dict:
    """Create separated synthetic BIO NER data for missing schemas: cancuoc, cmnd, passport."""
    ner_dir = PROC / "information_extraction" / "synthetic_ner"
    ner_dir.mkdir(parents=True, exist_ok=True)

    labels = [
        "O",
        "B-id_number", "I-id_number",
        "B-full_name", "I-full_name",
        "B-date_of_birth",
        "B-gender",
        "B-nationality", "I-nationality",
        "B-place_of_origin", "I-place_of_origin",
        "B-place_of_residence", "I-place_of_residence",
        "B-issue_date",
        "B-expiry_date",
        "B-mrz",
    ]
    (ner_dir / "labels.json").write_text(
        json.dumps({"labels": labels, "label2id": {l: i for i, l in enumerate(labels)}, "id2label": {str(i): l for i, l in enumerate(labels)}}, indent=2),
        encoding="utf-8",
    )

    def add_ent(toks: List[str], tags: List[str], text: str, ent: str, single: bool = False) -> None:
        words = text.split()
        for i, w in enumerate(words):
            toks.append(w)
            tags.append(f"B-{ent}" if (i == 0 or single) else f"I-{ent}")

    samples_by_split = {"train": [], "valid": [], "test": []}
    for doc_type in ["cancuoc", "cmnd", "passport"]:
        for idx in range(300):
            sp = "train" if idx < 240 else ("valid" if idx < 270 else "test")
            p = random_person(rng)
            toks: List[str] = []
            tags: List[str] = []
            if doc_type == "cancuoc":
                for w in ["THE", "CAN", "CUOC", "So", "dinh", "danh"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["id_number_12"], "id_number")
                for w in ["Ho", "ten"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["full_name"], "full_name")
                for w in ["Ngay", "sinh"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["date_of_birth"], "date_of_birth", single=True)
                for w in ["Gioi", "tinh"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["sex"], "gender", single=True)
                for w in ["Quoc", "tich"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["nationality"], "nationality")
                for w in ["Noi", "cu", "tru"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["place_of_residence"], "place_of_residence")
                for w in ["Ngay", "cap"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["issue_date"], "issue_date", single=True)
            elif doc_type == "cmnd":
                for w in ["CHUNG", "MINH", "NHAN", "DAN", "So"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["cmnd_9"], "id_number")
                for w in ["Ho", "ten"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["full_name"], "full_name")
                for w in ["Sinh", "ngay"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["date_of_birth"], "date_of_birth", single=True)
                for w in ["Nguyen", "quan"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["place_of_origin"], "place_of_origin")
                for w in ["DKHK", "thuong", "tru"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["place_of_residence"], "place_of_residence")
                for w in ["Ngay", "cap"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["issue_date"], "issue_date", single=True)
            else:
                for w in ["HO", "CHIEU", "So"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["passport_no"], "id_number")
                for w in ["Ho", "va", "ten"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["full_name"], "full_name")
                for w in ["Quoc", "tich"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["nationality"], "nationality")
                for w in ["Ngay", "sinh"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["date_of_birth"], "date_of_birth", single=True)
                for w in ["Noi", "sinh"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["place_of_origin"], "place_of_origin")
                for w in ["Co", "gia", "tri", "den"]:
                    toks.append(w); tags.append("O")
                add_ent(toks, tags, p["expiry_date"], "expiry_date", single=True)
                add_ent(toks, tags, p["mrz_line1"], "mrz", single=True)
                add_ent(toks, tags, p["mrz_line2"], "mrz", single=True)

            samples_by_split[sp].append({"id": f"syn_{doc_type}_{idx:04d}", "doc_type": doc_type, "tokens": toks, "ner_tags": tags})

    for sp, rows in samples_by_split.items():
        with open(ner_dir / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {sp: len(rows) for sp, rows in samples_by_split.items()}


def build_e2e_evaluation(rng: random.Random) -> dict:
    """Create independent 45-sample End-to-End evaluation set across all 9 document classes."""
    im_dir = E2E_DIR / "images"
    im_dir.mkdir(parents=True, exist_ok=True)
    all_field_keys = [
        "id_number", "full_name", "date_of_birth", "sex", "nationality",
        "place_of_origin", "place_of_residence", "issue_date", "expiry_date", "license_class", "mrz_lines",
    ]
    records = []
    for doc_cls in UNIFIED_CLASSES:
        doc_type, side = (doc_cls.rsplit("_", 1) if doc_cls != "passport_info_page" else ("passport", "info_page"))
        for i in range(5):
            person = random_person(rng)
            card, fields = render_card_template(doc_cls, person, rng)
            img, corners = place_on_background(card, rng)
            fname = f"e2e_{doc_cls}_{i:02d}.jpg"
            cv2.imwrite(str(im_dir / fname), img)
            full_fields = {}
            missing_fields = []
            for k in all_field_keys:
                if k in fields:
                    full_fields[k] = fields[k]
                else:
                    full_fields[k] = None
                    missing_fields.append(k)
            records.append(
                {
                    "sample_id": f"e2e_{doc_cls}_{i:02d}",
                    "image_path": f"images/{fname}",
                    "document_class": doc_cls,
                    "document_type": doc_type,
                    "document_side": side,
                    "corners_xy": [[round(float(x), 2), round(float(y), 2)] for x, y in corners],
                    "fields": full_fields,
                    "not_present_fields": missing_fields,
                    "source": "synthetic_research_mockup (generate_synthetic_docs.py)",
                    "license": "MIT",
                    "labeling_method": "Exact programmatic ground truth from template renderer before perspective warp",
                }
            )
    (E2E_DIR / "ground_truth.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )
    return {"samples": len(records), "classes": len(UNIFIED_CLASSES)}


def main() -> None:
    rng = random.Random(20261201)
    yolo_res = write_yolo_datasets(rng)
    ner_res = build_synthetic_ner(rng)
    e2e_res = build_e2e_evaluation(rng)
    print(json.dumps({"synthetic_docs": yolo_res, "synthetic_ner": ner_res, "e2e_eval": e2e_res}, indent=2))


if __name__ == "__main__":
    main()
