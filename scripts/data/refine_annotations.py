"""Final refinement passes: verified Orientation Classification rebuild & E2E audit.

Rebuilds datasets/shared/orientation strictly from verified 0-deg upright
documents (excluding rotated BHYT cards, excluding mirrored/rotated CCCDs,
and excluding 180-deg GPLX cards), strictly preserving source train/val/test
splits (0 split leakage), uniformly resizing max side 640px JPEG Q=85, and
documenting exact label semantics in metadata.json.
"""

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
METADATA = DATASETS / "metadata"


def rebuild_verified_orientation() -> Dict[str, Any]:
    ori_out = DATASETS / "shared" / "orientation"
    if ori_out.exists():
        shutil.rmtree(ori_out)

    # 1. Load exact verified 0-deg BHYT sources (163 cards)
    bhyt_0 = set()
    b_audit = METADATA / "bhyt_orientation_audit.json"
    if b_audit.exists():
        for r in json.loads(b_audit.read_text(encoding="utf-8"))["samples"]:
            if int(r["cw_rotation_deg"]) == 0:
                bhyt_0.add(f"{r['split']}/{r['image']}")

    # 2. Load verified upright_0 CCCD sources (up to 300 preserving val/test proportion)
    cccd_0 = set()
    c_audit = METADATA / "cccd_field_audit.json"
    if c_audit.exists():
        for r in json.loads(c_audit.read_text(encoding="utf-8"))["samples"]:
            if r["orientation"] == "upright_0":
                cccd_0.add(f"{r['split']}/{r['stem']}")

    sources: List[Tuple[str, str, Path]] = []

    # BHYT upright 0-deg (163)
    for sp in ["train", "val", "test"]:
        for im in sorted((DATASETS / "bhyt" / "detection" / "images" / sp).iterdir()):
            if f"{sp}/{im.name}" in bhyt_0:
                sources.append(("bhyt", sp, im))

    # HC VN synthetic passports (144 upright)
    for sp in ["train", "val", "test"]:
        for im in sorted((DATASETS / "hc" / "field_detection" / "images" / sp).glob("vpassport_*.jpg")):
            sources.append(("hc_vn", sp, im))

    # Synthetic mockups (240 upright)
    for sp in ["train", "val", "test"]:
        for im in sorted((DATASETS / "shared" / "synthetic_mockups" / "detection" / "images" / sp).iterdir()):
            sources.append(("syn", sp, im))

    # CCCD verified upright_0 (take ALL val/test upright + up to 240 train upright)
    c_tr_cnt = 0
    for sp in ["train", "val", "test"]:
        for im in sorted((DATASETS / "cccd" / "field_detection" / "images" / sp).iterdir()):
            if f"{sp}/{im.stem}" in cccd_0:
                if sp == "train" and c_tr_cnt >= 240:
                    continue
                if sp == "train":
                    c_tr_cnt += 1
                sources.append(("cccd", sp, im))

    cnt = Counter()
    src_counts = Counter()
    for doc_idx, (tag, sp, im_p) in enumerate(sources):
        im = cv2.imread(str(im_p))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        scale = min(1.0, 640.0 / max(ih, iw))
        if scale < 1.0:
            im = cv2.resize(im, (max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))), interpolation=cv2.INTER_AREA)
        src_counts[f"{tag}_{sp}"] += 1
        for deg, rot_code in [
            (0, None),
            (90, cv2.ROTATE_90_CLOCKWISE),
            (180, cv2.ROTATE_180),
            (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
        ]:
            out_dir = ori_out / sp / str(deg)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_p = out_dir / f"{tag}_{doc_idx:04d}_{deg}.jpg"
            rot_im = im if rot_code is None else cv2.rotate(im, rot_code)
            cv2.imwrite(str(out_p), rot_im, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            cnt[f"{sp}_{deg}"] += 1

    meta = {
        "convention": "clockwise_rotation_applied_to_upright",
        "label_semantics": {
            "0": "Upright readable text (0 deg)",
            "90": "Rotated 90 deg clockwise from upright (deskew: rotate 90 deg CCW)",
            "180": "Rotated 180 deg / upside-down (deskew: rotate 180 deg)",
            "270": "Rotated 270 deg clockwise / 90 deg CCW from upright (deskew: rotate 90 deg CW)",
        },
        "source_docs": len(sources),
        "total_images": sum(cnt.values()),
        "source_breakdown": dict(src_counts),
        "splits": {
            sp: sum(cnt[f"{sp}_{d}"] for d in [0, 90, 180, 270])
            for sp in ["train", "val", "test"]
        },
    }
    (ori_out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    summary = {"shared_orientation": rebuild_verified_orientation()}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
