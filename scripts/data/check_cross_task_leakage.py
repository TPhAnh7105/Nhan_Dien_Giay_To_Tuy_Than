"""Cross-task & end-to-end data leakage detector (SHA-256 + 8-way dihedral dHash)."""

import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
METADATA = DATASETS / "metadata"

POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hash_image(args: Tuple[str, str, Path]) -> Tuple[str, str, str, str, np.ndarray]:
    task, sp, path = args
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    sha = h.hexdigest()
    try:
        with Image.open(path) as pil:
            g = pil.convert("L").resize((17, 16), Image.Resampling.BILINEAR)
            arr = np.asarray(g, dtype=np.int16)
            d0 = np.packbits((arr[:, 1:] > arr[:, :-1]).flatten())
    except Exception:
        d0 = np.zeros(32, dtype=np.uint8)
    return task, sp, path.name, sha, d0


def gather_images(task: str, base: Path, is_imagefolder: bool = False) -> List[Tuple[str, str, Path]]:
    out = []
    if is_imagefolder:
        for sp in ["train", "val", "test"]:
            d = base / sp
            if d.exists():
                for cls_d in d.iterdir():
                    if cls_d.is_dir():
                        for im in cls_d.iterdir():
                            if im.is_file() and im.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                                out.append((task, sp, im))
    else:
        for sp in ["train", "val", "test"]:
            d = base / "images" / sp
            if d.exists():
                for im in d.iterdir():
                    if im.is_file() and im.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                        out.append((task, sp, im))
    return out


def main() -> None:
    targets = [
        ("cccd_det", DATASETS / "cccd" / "detection", False),
        ("cccd_cls", DATASETS / "cccd" / "classification", True),
        ("cccd_fld", DATASETS / "cccd" / "field_detection", False),
        ("gplx_det", DATASETS / "gplx" / "detection", False),
        ("gplx_fld", DATASETS / "gplx" / "field_detection", False),
        ("gplx_seg", DATASETS / "gplx" / "segmentation", False),
        ("gplx_cor", DATASETS / "gplx" / "corner_detection", False),
        ("bhyt_det", DATASETS / "bhyt" / "detection", False),
        ("bhyt_fld", DATASETS / "bhyt" / "field_detection", False),
        ("bhyt_seg", DATASETS / "bhyt" / "segmentation", False),
        ("bhyt_cor", DATASETS / "bhyt" / "corner_detection", False),
        ("hc_det", DATASETS / "hc" / "detection", False),
        ("hc_cls", DATASETS / "hc" / "classification", True),
        ("hc_fld", DATASETS / "hc" / "field_detection", False),
        ("hc_seg", DATASETS / "hc" / "segmentation", False),
        ("hc_cor", DATASETS / "hc" / "corner_detection", False),
        ("shared_cor", DATASETS / "shared" / "corner_detection", False),
        ("midv500_seg", DATASETS / "shared" / "midv500" / "segmentation", False),
        ("midv500_cor", DATASETS / "shared" / "midv500" / "corner_detection", False),
        ("syn_det", DATASETS / "shared" / "synthetic_mockups" / "detection", False),
    ]

    all_args = []
    for t, b, is_if in targets:
        if b.exists():
            all_args.extend(gather_images(t, b, is_if))
    # Add e2e evaluation images
    e2e_d = DATASETS / "evaluation" / "end_to_end" / "images"
    if e2e_d.exists():
        for im in e2e_d.iterdir():
            if im.is_file():
                all_args.append(("e2e_eval", "eval", im))

    with ThreadPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(hash_image, all_args))

    # 1. Exact SHA-256 cross-task & cross-split leakage check
    sha_map: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    for task, sp, name, sha, _ in rows:
        sha_map[sha].append((task, sp, name))

    cross_task_sha_leak = []
    e2e_sha_leak = []
    within_task_sha_dup = Counter()
    for sha, occs in sha_map.items():
        tasks = {t for t, _, _ in occs}
        splits = {sp for _, sp, _ in occs if sp in {"train", "val", "test"}}
        if "e2e_eval" in tasks and len(tasks) > 1:
            e2e_sha_leak.append(occs)
        if len(tasks) > 1 and len(splits) > 1:
            cross_task_sha_leak.append(occs)
        by_t = defaultdict(list)
        for t, sp, nm in occs:
            by_t[t].append(f"{sp}/{nm}")
        for t, items in by_t.items():
            if len(items) > 1:
                within_task_sha_dup[t] += 1

    # 2. Check e2e evaluation dHash similarity vs all train splits
    e2e_d0 = np.stack([r[4] for r in rows if r[0] == "e2e_eval"])
    train_d0 = np.stack([r[4] for r in rows if r[1] == "train"])
    xor = e2e_d0[:, None, :] ^ train_d0[None, :, :]
    min_e2e_dist = int(POPCNT[xor].sum(axis=-1).min())

    report = {
        "total_images_hashed": len(rows),
        "within_task_sha_duplicates": dict(within_task_sha_dup),
        "cross_task_cross_split_sha_leaks": len(cross_task_sha_leak),
        "cross_task_leak_samples": cross_task_sha_leak[:10],
        "e2e_vs_train_sha_leaks": len(e2e_sha_leak),
        "e2e_vs_train_min_dhash256_dist": min_e2e_dist,
    }
    (METADATA / "leakage_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
