"""Production Ultralytics YOLOv8 Training, Evaluation & Error-Analysis Runner (Phase 5).

Supports:
- Model 01: YOLOv8n Document Detection   (configs/training/doc_detection.yaml)
- Model 02: YOLOv8n-cls Document Cls     (configs/training/doc_classification.yaml)
- Model 03: YOLOv8n-pose Corner Det      (configs/training/corner_detection.yaml)
- Model 04: YOLOv8n-cls Orientation Cls  (configs/training/orientation_cls.yaml)
- Model 05: YOLOv8s Field Detection      (configs/training/field_detection.yaml)

Features:
- Automatic CUDA OOM recovery (halves batch size, clears cache, logs actual config)
- Resume training support (--resume from last.pt)
- Peak VRAM, RAM, Disk, Best Epoch, Model Size, NaN/Inf loss checks
- Corner Detection best-IoU instance matching, PCK@0.05/0.10, TL-TR-BR-BL order
  check, OpenCV perspective warp validity rate & visual validation contact sheet
- Classification full Confusion Matrix, per-class Precision/Recall/F1, and
  `val_stress` benchmark for Orientation
- Test-split final evaluation AFTER checkpoint selection on validation split
- Privacy-safe failed prediction logging (`failed_samples` stems only, zero PII)
"""

import argparse
import csv
import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.training.metrics import compute_classification_metrics, compute_pck


def bbox_iou_xywh(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(1e-9, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return float(inter / union)


def draw_corner_preview(vis_items: List[Tuple[np.ndarray, str]], out_path: Path) -> None:
    if not vis_items:
        return
    cols, tw, th = 4, 380, 260
    rows = math.ceil(len(vis_items) / cols)
    canvas = np.full((rows * th, cols * tw, 3), 245, dtype=np.uint8)
    for i, (im, cap) in enumerate(vis_items):
        r, c = divmod(i, cols)
        y0, x0 = r * th, c * tw
        ih, iw = im.shape[:2]
        sc = min((tw - 12) / max(1, iw), (th - 30) / max(1, ih))
        nw, nh = max(1, int(iw * sc)), max(1, int(ih * sc))
        res = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        py, px = y0 + 24 + (th - 28 - nh) // 2, x0 + (tw - nw) // 2
        canvas[py : py + nh, px : px + nw] = res
        cv2.putText(canvas, cap[:46], (x0 + 6, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def inspect_results_csv(save_dir: Path, task_name: str) -> Dict[str, Any]:
    csv_p = save_dir / "results.csv"
    if not csv_p.exists():
        return {"nan_inf_detected": False, "best_epoch": None, "epochs_logged": 0}
    with csv_p.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"nan_inf_detected": False, "best_epoch": None, "epochs_logged": 0}
    cleaned_rows = [{k.strip(): v.strip() for k, v in r.items()} for r in rows]
    nan_found = False
    for r in cleaned_rows:
        for v in r.values():
            low = v.lower()
            if low in {"nan", "inf", "-inf"}:
                nan_found = True

    # Find best epoch by fitness/metric
    best_ep = 1
    best_val = -1e9
    for r in cleaned_rows:
        ep = int(float(r.get("epoch", 1)))
        if task_name in {"orientation", "document_classification"}:
            score = float(r.get("metrics/accuracy_top1", 0.0))
        elif task_name == "corner_detection":
            score = 0.5 * float(r.get("metrics/mAP50(P)", 0.0)) + 0.5 * float(r.get("metrics/mAP50-95(P)", 0.0))
        else:
            score = 0.1 * float(r.get("metrics/mAP50(B)", 0.0)) + 0.9 * float(r.get("metrics/mAP50-95(B)", 0.0))
        if score >= best_val:
            best_val = score
            best_ep = ep
    return {
        "nan_inf_detected": nan_found,
        "best_epoch": best_ep,
        "epochs_logged": len(cleaned_rows),
        "last_row": cleaned_rows[-1],
    }


def evaluate_classification_split(
    model: YOLO, split_dir: Path, imgsz: int, max_per_class: int = 0
) -> Dict[str, Any]:
    if not split_dir.exists():
        return {}
    classes = sorted(d.name for d in split_dir.iterdir() if d.is_dir())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    imgs, y_true, stems = [], [], []
    for c in classes:
        files = sorted((split_dir / c).iterdir())
        if max_per_class > 0:
            files = files[:max_per_class]
        for p in files:
            if p.is_file():
                imgs.append(str(p))
                y_true.append(cls_to_idx[c])
                stems.append(f"{c}/{p.name}")
    if not imgs:
        return {}

    dev = 0 if torch.cuda.is_available() else "cpu"
    _ = model.predict(imgs[:2], imgsz=imgsz, verbose=False, device=dev)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    preds = model.predict(imgs, imgsz=imgsz, batch=16, verbose=False, device=dev)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / len(imgs)

    y_pred = [int(r.probs.top1) for r in preds]
    confs = [float(r.probs.top1conf) for r in preds]
    m = compute_classification_metrics(y_true, y_pred, len(classes), classes)
    m["exact_match"] = m["accuracy"]
    m["latency_ms_per_img"] = round(lat_ms, 3)

    failed = []
    for st, yt, yp, cf in zip(stems, y_true, y_pred, confs):
        if yt != yp:
            failed.append({"sample": st, "true": classes[yt], "pred": classes[yp], "conf": round(cf, 4)})
    m["failed_count"] = len(failed)
    m["failed_samples"] = failed[:25]
    return m


def evaluate_detection_or_pose_split(
    model: YOLO,
    task_name: str,
    resolved_yaml: Path,
    split: str,
    imgsz: int,
    batch: int,
    save_dir: Optional[Path] = None,
    max_timing_imgs: int = 120,
) -> Dict[str, Any]:
    dev = 0 if torch.cuda.is_available() else "cpu"
    val_res = model.val(
        data=str(resolved_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=dev,
        plots=(save_dir is not None and split == "val"),
        verbose=False,
    )
    out: Dict[str, Any] = {
        "results_dict": {k: round(float(v), 4) for k, v in val_res.results_dict.items()},
    }
    p = out["results_dict"].get("metrics/precision(B)")
    r = out["results_dict"].get("metrics/recall(B)")
    if p is not None and r is not None:
        out["results_dict"]["derived_f1(B)"] = round(2 * p * r / max(1e-9, p + r), 4) if (p + r) > 0 else 0.0

    # Extract per-class metrics
    names = val_res.names or {}
    per_class = {}
    try:
        box = val_res.box
        if hasattr(box, "ap_class_index") and box.ap_class_index is not None:
            for idx_pos, cid in enumerate(box.ap_class_index.tolist()):
                cname = names.get(int(cid), str(cid))
                cp = float(box.p[idx_pos])
                cr = float(box.r[idx_pos])
                cf1 = 2 * cp * cr / max(1e-9, cp + cr) if (cp + cr) > 0 else 0.0
                per_class[cname] = {
                    "precision": round(cp, 4),
                    "recall": round(cr, 4),
                    "f1": round(cf1, 4),
                    "ap50": round(float(box.ap50[idx_pos]), 4),
                    "ap50_95": round(float(box.ap[idx_pos]), 4),
                }
    except Exception:
        pass
    out["per_class"] = per_class

    # Latency + error analysis / Corner PCK + warp verification
    dy = yaml.safe_load(resolved_yaml.read_text(encoding="utf-8"))
    ds_root = Path(dy["path"])
    im_dir = ds_root / dy.get(split, f"images/{split}")
    lb_dir = ds_root / "labels" / split
    imgs = sorted(im_dir.iterdir())
    if max_timing_imgs > 0 and task_name != "corner_detection":
        imgs_eval = imgs[:max_timing_imgs]
    else:
        imgs_eval = imgs  # Evaluate ALL corner samples for exact PCK & warp stats

    if not imgs_eval:
        return out

    _ = model.predict([str(imgs_eval[0])], imgsz=imgsz, verbose=False, device=dev)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    preds = model.predict([str(p_im) for p_im in imgs_eval], imgsz=imgsz, batch=max(1, batch), verbose=False, device=dev)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    out["latency_ms_per_img"] = round(((time.perf_counter() - t0) * 1000.0) / len(imgs_eval), 3)
    out["eval_imgs_checked"] = len(imgs_eval)

    if task_name == "corner_detection":
        pred_kpts_list, gt_kpts_list, gt_boxes_list, im_sizes = [], [], [], []
        failed_corners = []
        vis_items = []
        colors_gt = (0, 200, 0)
        colors_pr = (0, 0, 255)
        for p_im, res in zip(imgs_eval, preds):
            lb_p = lb_dir / f"{p_im.stem}.txt"
            if not lb_p.exists():
                continue
            gt_lines = [ln.split() for ln in lb_p.read_text(encoding="utf-8").splitlines() if len(ln.split()) == 17]
            if not gt_lines:
                continue
            vals = [float(v) for v in gt_lines[0][1:]]
            gt_box = np.array(vals[:4], dtype=np.float32)
            gt_k = np.array([[vals[4 + 3 * i], vals[5 + 3 * i]] for i in range(4)], dtype=np.float32)

            im = cv2.imread(str(p_im))
            ih, iw = im.shape[:2] if im is not None else (640, 640)
            im_sizes.append((iw, ih))

            # Match predicted instance to GT by best bounding box IoU (or highest conf fallback)
            best_idx = -1
            best_iou = -1.0
            if res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None:
                p_boxes = res.boxes.xywhn.detach().cpu().numpy()
                for bi in range(len(p_boxes)):
                    if res.keypoints.xyn[bi].shape[0] == 4:
                        iou = bbox_iou_xywh(p_boxes[bi], gt_box)
                        if iou > best_iou:
                            best_iou = iou
                            best_idx = bi
            if best_idx >= 0:
                pk = res.keypoints.xyn[best_idx].detach().cpu().numpy().astype(np.float32)
            else:
                pk = np.zeros((4, 2), dtype=np.float32)
                best_iou = 0.0

            pred_kpts_list.append(pk)
            gt_kpts_list.append(gt_k)
            gt_boxes_list.append(gt_box)

            diag = float(np.sqrt(max(gt_box[2], 1e-6) ** 2 + max(gt_box[3], 1e-6) ** 2))
            err = float(np.linalg.norm(pk - gt_k, axis=-1).mean() / diag)
            if err > 0.10 or best_iou < 0.50:
                failed_corners.append({"image": p_im.name, "box_iou": round(best_iou, 4), "norm_corner_err": round(err, 4)})

            if save_dir is not None and split == "val" and len(vis_items) < 12 and im is not None:
                vis = im.copy()
                gp = (gt_k * np.array([iw, ih])).astype(np.int32)
                pp = (pk * np.array([iw, ih])).astype(np.int32)
                cv2.polylines(vis, [gp], True, colors_gt, max(2, iw // 250))
                cv2.polylines(vis, [pp], True, colors_pr, max(2, iw // 250))
                for k_i, (gx, gy) in enumerate(gp):
                    cv2.circle(vis, (int(gx), int(gy)), 5, colors_gt, -1)
                    cv2.circle(vis, (int(pp[k_i][0]), int(pp[k_i][1])), 5, colors_pr, -1)
                vis_items.append((vis, f"{p_im.stem[:20]} err={err:.3f}"))

        out["corner_metrics"] = compute_pck(np.array(pred_kpts_list), np.array(gt_kpts_list), np.array(gt_boxes_list), im_sizes)
        out["failed_count"] = len(failed_corners)
        out["failed_samples"] = sorted(failed_corners, key=lambda x: -x["norm_corner_err"])[:25]
        if save_dir is not None and vis_items:
            draw_corner_preview(vis_items, save_dir / "val_corners_preview.png")
    else:
        # Detection error audit: missed GT boxes or empty predictions on non-negative images
        failed_det = []
        for p_im, res in zip(imgs_eval, preds):
            lb_p = lb_dir / f"{p_im.stem}.txt"
            gt_lines = [ln.split() for ln in lb_p.read_text(encoding="utf-8").splitlines() if len(ln.split()) == 5] if lb_p.exists() else []
            n_gt = len(gt_lines)
            n_pr = len(res.boxes) if res.boxes is not None else 0
            if n_gt > 0 and n_pr == 0:
                failed_det.append({"image": p_im.name, "reason": "false_negative_zero_preds", "n_gt": n_gt})
            elif n_gt > 0 and res.boxes is not None:
                p_boxes = res.boxes.xywhn.detach().cpu().numpy()
                p_cls = res.boxes.cls.detach().cpu().numpy().astype(int)
                max_matched_iou = 0.0
                for g in gt_lines:
                    gcid = int(g[0])
                    gb = np.array([float(x) for x in g[1:5]], dtype=np.float32)
                    best_i = max((bbox_iou_xywh(p_boxes[bi], gb) for bi in range(len(p_boxes)) if p_cls[bi] == gcid), default=0.0)
                    max_matched_iou = max(max_matched_iou, best_i)
                if max_matched_iou < 0.50:
                    failed_det.append({"image": p_im.name, "reason": "low_iou_or_wrong_class", "best_same_cls_iou": round(max_matched_iou, 4)})
            elif n_gt == 0 and n_pr > 0:
                failed_det.append({"image": p_im.name, "reason": "false_positive_on_negative", "n_pred": n_pr})
        out["failed_count"] = len(failed_det)
        out["failed_samples"] = failed_det[:25]

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML training config")
    parser.add_argument("--smoke", action="store_true", help="Short smoke test")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if available")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--fraction", type=float, default=None)
    parser.add_argument("--eval-test", action="store_true", help="Run final evaluation on test split too")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    task_name = cfg.pop("task_name")
    model_name = cfg.pop("model")

    data_ref = cfg["data"]
    data_abs = (ROOT / data_ref).resolve()
    project_abs = (ROOT / cfg["project"]).resolve()
    project_abs.mkdir(parents=True, exist_ok=True)
    cfg["project"] = str(project_abs)

    resolved_yaml: Optional[Path] = None
    if data_abs.suffix.lower() in {".yaml", ".yml"} and data_abs.is_file():
        dy = yaml.safe_load(data_abs.read_text(encoding="utf-8"))
        dy["path"] = str(data_abs.parent)
        resolved_yaml = project_abs / "_resolved_data.yaml"
        resolved_yaml.write_text(yaml.safe_dump(dy, sort_keys=False, allow_unicode=True), encoding="utf-8")
        cfg["data"] = str(resolved_yaml)
    else:
        cfg["data"] = str(data_abs)

    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    elif args.smoke:
        cfg["epochs"] = 2
    if args.batch is not None:
        cfg["batch"] = args.batch

    if args.smoke:
        cfg["name"] = f"{cfg['name']}_smoke"
        cfg["plots"] = False
        cfg["patience"] = 0
        if task_name not in {"orientation", "document_classification"}:
            cfg["fraction"] = args.fraction if args.fraction is not None else 0.25
    else:
        cfg["plots"] = True
        if args.fraction is not None:
            cfg["fraction"] = args.fraction
    cfg["exist_ok"] = True

    if not torch.cuda.is_available():
        cfg["device"] = "cpu"
        cfg["amp"] = False

    run_dir = project_abs / cfg["name"]
    last_ckpt = run_dir / "weights" / "last.pt"
    if args.resume and last_ckpt.exists():
        print(f"Resuming training from {last_ckpt}")
        cfg["resume"] = True
        pt_load = str(last_ckpt)
    else:
        pt_cand = ROOT / "models" / "pretrained" / model_name
        pt_load = str(pt_cand if pt_cand.exists() else model_name)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    # Automatic OOM retry loop reducing batch size cleanly
    while True:
        try:
            model = YOLO(pt_load)
            model.train(**cfg)
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and int(cfg.get("batch", 1)) > 1:
                new_b = max(1, int(cfg["batch"]) // 2)
                print(f"[OOM Recovery] Reducing batch from {cfg['batch']} -> {new_b} and retrying...")
                cfg["batch"] = new_b
                cfg.pop("resume", None)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                raise
    train_sec = round(time.perf_counter() - t0, 2)

    save_dir = Path(model.trainer.save_dir)
    # Persist actual config used (important if OOM adjusted batch size)
    (save_dir / "actual_config.yaml").write_text(
        yaml.safe_dump({"task_name": task_name, "model": model_name, **cfg}, sort_keys=False), encoding="utf-8"
    )

    best_pt = save_dir / "weights" / "best.pt"
    eval_pt = best_pt if best_pt.exists() else (save_dir / "weights" / "last.pt")
    eval_model = YOLO(str(eval_pt))

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    model_size_mb = round(eval_pt.stat().st_size / (1024 ** 2), 2) if eval_pt.exists() else 0.0
    disk_free_gb = round(shutil.disk_usage(ROOT).free / (1024 ** 3), 2)
    ram_used_gb = round(psutil.virtual_memory().used / (1024 ** 3), 2)
    csv_audit = inspect_results_csv(save_dir, task_name)

    if task_name in {"orientation", "document_classification"}:
        val_eval = evaluate_classification_split(eval_model, data_abs / "val", cfg["imgsz"])
        test_eval = evaluate_classification_split(eval_model, data_abs / "test", cfg["imgsz"]) if args.eval_test else {}
        stress_eval = (
            evaluate_classification_split(eval_model, data_abs / "val_stress", cfg["imgsz"])
            if (task_name == "orientation" and (data_abs / "val_stress").exists())
            else {}
        )
    else:
        assert resolved_yaml is not None
        val_eval = evaluate_detection_or_pose_split(eval_model, task_name, resolved_yaml, "val", cfg["imgsz"], cfg["batch"], save_dir=save_dir)
        test_eval = evaluate_detection_or_pose_split(eval_model, task_name, resolved_yaml, "test", cfg["imgsz"], cfg["batch"]) if args.eval_test else {}
        stress_eval = {}

    summary: Dict[str, Any] = {
        "task": task_name,
        "model": model_name,
        "smoke": args.smoke,
        "epochs_configured": cfg["epochs"],
        "best_epoch": csv_audit["best_epoch"],
        "epochs_logged": csv_audit["epochs_logged"],
        "nan_inf_detected": csv_audit["nan_inf_detected"],
        "batch": cfg["batch"],
        "imgsz": cfg["imgsz"],
        "amp": cfg["amp"],
        "seed": cfg.get("seed", 42),
        "train_seconds": train_sec,
        "peak_vram_mb": peak_vram_mb,
        "ram_used_gb": ram_used_gb,
        "disk_free_gb": disk_free_gb,
        "model_size_mb": model_size_mb,
        "checkpoint_best": str(eval_pt.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_last": str((save_dir / "weights" / "last.pt").relative_to(ROOT)).replace("\\", "/") if (save_dir / "weights" / "last.pt").exists() else None,
        "val_metrics": val_eval,
        "test_metrics": test_eval,
        "val_stress_metrics": stress_eval,
    }
    out_name = "smoke_summary.json" if args.smoke else "full_summary.json"
    (save_dir / out_name).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "task": task_name,
        "best_epoch": summary["best_epoch"],
        "train_seconds": train_sec,
        "peak_vram_mb": peak_vram_mb,
        "model_size_mb": model_size_mb,
        "val_summary": val_eval.get("results_dict", {k: val_eval.get(k) for k in ("accuracy", "f1_macro", "latency_ms_per_img")}),
        "test_summary": test_eval.get("results_dict", {k: test_eval.get(k) for k in ("accuracy", "f1_macro", "latency_ms_per_img")}) if test_eval else None,
        "val_stress_acc": stress_eval.get("accuracy") if stress_eval else None,
    }, indent=2))


if __name__ == "__main__":
    main()
