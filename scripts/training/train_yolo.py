"""Unified Ultralytics YOLOv8 Training & Smoke-Test Runner (Phase 4).

Supports:
- YOLOv8n Document Detection   (configs/training/doc_detection.yaml)
- YOLOv8n-pose Corner Detection (configs/training/corner_detection.yaml)
- YOLOv8n-cls Orientation Cls  (configs/training/orientation_cls.yaml)
- YOLOv8s Field Detection       (configs/training/field_detection.yaml)

In --smoke mode, verifies CUDA training for N epochs (default 2), runs validation
on the corresponding split, computes task-specific metrics (mAP, P, R, F1, PCK,
Exact Match/Acc) and GPU inference latency (ms/image), and outputs a JSON report.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.training.metrics import compute_classification_metrics, compute_pck


def evaluate_yolo_extra_metrics(model: YOLO, task_name: str, data_ref: str, imgsz: int) -> Dict[str, Any]:
    """Compute PCK / Macro-F1 / Exact Match & per-image inference latency on val split."""
    if task_name == "orientation":
        val_root = ROOT / data_ref / "val"
        classes = sorted(d.name for d in val_root.iterdir() if d.is_dir())
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        imgs, y_true = [], []
        for c in classes:
            for p in sorted((val_root / c).iterdir())[:40]:
                imgs.append(str(p))
                y_true.append(cls_to_idx[c])
        if not imgs:
            return {}
        # Warmup
        _ = model.predict(imgs[:2], imgsz=imgsz, verbose=False, device=0 if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        preds = model.predict(imgs, imgsz=imgsz, batch=16, verbose=False, device=0 if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_ms = ((time.perf_counter() - t0) * 1000.0) / len(imgs)
        y_pred = [int(r.probs.top1) for r in preds]
        m = compute_classification_metrics(y_true, y_pred, len(classes))
        m["exact_match"] = m["accuracy"]
        m["latency_ms_per_img"] = round(lat_ms, 3)
        return m

    # Detection or Pose
    val_im_dir = ROOT / Path(data_ref).parent / "images" / "val"
    val_lb_dir = ROOT / Path(data_ref).parent / "labels" / "val"
    val_imgs = sorted(val_im_dir.iterdir())[:80]
    if not val_imgs:
        return {}
    _ = model.predict([str(val_imgs[0])], imgsz=imgsz, verbose=False, device=0 if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    preds = model.predict([str(p) for p in val_imgs], imgsz=imgsz, batch=8, verbose=False, device=0 if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / len(val_imgs)

    if task_name == "corner_detection":
        pred_kpts_list, gt_kpts_list, gt_boxes_list = [], [], []
        for p, r in zip(val_imgs, preds):
            lb = val_lb_dir / f"{p.stem}.txt"
            if not lb.exists():
                continue
            gt_lines = [ln.split() for ln in lb.read_text(encoding="utf-8").splitlines() if len(ln.split()) == 17]
            if not gt_lines:
                continue
            vals = [float(v) for v in gt_lines[0][1:]]
            gk = np.array([[vals[4 + 3 * i], vals[5 + 3 * i]] for i in range(4)], dtype=np.float32)
            gb = np.array(vals[:4], dtype=np.float32)
            if r.keypoints is not None and len(r.keypoints.xyn) > 0 and r.keypoints.xyn[0].shape[0] == 4:
                pk = r.keypoints.xyn[0].detach().cpu().numpy().astype(np.float32)
            else:
                pk = np.zeros((4, 2), dtype=np.float32)
            pred_kpts_list.append(pk)
            gt_kpts_list.append(gk)
            gt_boxes_list.append(gb)
        pck = compute_pck(np.array(pred_kpts_list), np.array(gt_kpts_list), np.array(gt_boxes_list)) if gt_kpts_list else {}
        pck["latency_ms_per_img"] = round(lat_ms, 3)
        return pck

    return {"eval_imgs_timed": len(val_imgs), "latency_ms_per_img": round(lat_ms, 3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML training config")
    parser.add_argument("--smoke", action="store_true", help="Run smoke test (short epochs + fast fraction)")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--fraction", type=float, default=None, help="Override training dataset fraction")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    task_name = cfg.pop("task_name")
    model_name = cfg.pop("model")

    data_ref = cfg["data"]
    data_abs = (ROOT / data_ref).resolve()
    if data_abs.suffix.lower() in {".yaml", ".yml"} and data_abs.is_file():
        dy = yaml.safe_load(data_abs.read_text(encoding="utf-8"))
        dy["path"] = str(data_abs.parent)
        resolved_dir = ROOT / cfg["project"]
        resolved_dir.mkdir(parents=True, exist_ok=True)
        resolved_yaml = resolved_dir / "_resolved_data.yaml"
        resolved_yaml.write_text(yaml.safe_dump(dy, sort_keys=False, allow_unicode=True), encoding="utf-8")
        cfg["data"] = str(resolved_yaml)
    else:
        cfg["data"] = str(data_abs)
    cfg["project"] = str((ROOT / cfg["project"]).resolve())
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    elif args.smoke:
        cfg["epochs"] = 2
    if args.batch is not None:
        cfg["batch"] = args.batch
    if args.smoke:
        cfg["name"] = f"{cfg['name']}_smoke"
        cfg["exist_ok"] = True
        cfg["plots"] = False
        cfg["patience"] = 0
        if task_name != "orientation":
            cfg["fraction"] = args.fraction if args.fraction is not None else 0.25
    elif args.fraction is not None:
        cfg["fraction"] = args.fraction

    if not torch.cuda.is_available():
        cfg["device"] = "cpu"
        cfg["amp"] = False

    # Use local pretrained weight in models/pretrained if downloaded there
    pt_cand = ROOT / "models" / "pretrained" / model_name
    model = YOLO(str(pt_cand if pt_cand.exists() else model_name))

    t0 = time.perf_counter()
    train_res = model.train(**cfg)
    train_sec = round(time.perf_counter() - t0, 2)

    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    eval_pt = best_pt if best_pt.exists() else last_pt

    eval_model = YOLO(str(eval_pt))
    val_metrics = eval_model.val(
        data=cfg["data"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        device=cfg["device"],
        plots=False,
        verbose=False,
    )

    extra = evaluate_yolo_extra_metrics(eval_model, task_name, data_ref, cfg["imgsz"])

    summary: Dict[str, Any] = {
        "task": task_name,
        "model": model_name,
        "smoke": args.smoke,
        "epochs": cfg["epochs"],
        "batch": cfg["batch"],
        "imgsz": cfg["imgsz"],
        "amp": cfg["amp"],
        "train_seconds": train_sec,
        "checkpoint": str(eval_pt.relative_to(ROOT)).replace("\\", "/"),
        "val_results": {k: round(float(v), 4) for k, v in val_metrics.results_dict.items()},
        "extra_metrics": extra,
    }
    # Derive F1 from box Precision & Recall when present
    p = summary["val_results"].get("metrics/precision(B)")
    r = summary["val_results"].get("metrics/recall(B)")
    if p is not None and r is not None:
        summary["val_results"]["derived_f1(B)"] = round(2 * p * r / max(1e-9, p + r), 4) if (p + r) > 0 else 0.0

    out_json = save_dir / "smoke_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
