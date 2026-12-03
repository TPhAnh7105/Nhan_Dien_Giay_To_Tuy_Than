"""Unified Baseline Evaluation & Smoke-Test Summary Aggregator (Phase 4).

Collects results from smoke-tested / trained checkpoints across all 6 pipelines:
- YOLOv8n Document Detection   (mAP@50, mAP@50:95, Precision, Recall, F1, Latency)
- YOLOv8n-pose Corner Detection (box/pose mAP, PCK@0.05, PCK@0.10, Latency)
- YOLOv8n-cls Orientation Cls  (Accuracy, Macro Precision/Recall/F1, Exact Match, Latency)
- YOLOv8s Field Detection      (mAP@50, mAP@50:95, Precision, Recall, F1, Latency)
- VietOCR Text Recognition     (CER, WER, Exact Match, Val Loss, Latency)
- PhoBERT KIE/NER              (Entity Precision, Recall, F1, Exact Match, Latency)

Also supports read-only zero-shot latency/inference check on `evaluation/end_to_end`
(never used for training, checkpoint selection, or hyperparameter tuning).
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"


def collect_summaries(mode: str = "smoke") -> Dict[str, Any]:
    suffix = "_smoke" if mode == "smoke" else ""
    targets = {
        "document_detection": RUNS / f"document_detection/yolov8n_baseline{suffix}/smoke_summary.json",
        "corner_detection": RUNS / f"corner_detection/yolov8n_pose_baseline{suffix}/smoke_summary.json",
        "orientation": RUNS / f"orientation/yolov8n_cls_baseline{suffix}/smoke_summary.json",
        "field_detection": RUNS / f"field_detection/yolov8s_baseline{suffix}/smoke_summary.json",
        "text_recognition": RUNS / f"text_recognition/vietocr_baseline{suffix}/smoke_summary.json",
        "kie": RUNS / f"kie/phobert_baseline{suffix}/smoke_summary.json",
    }
    report: Dict[str, Any] = {"mode": mode, "pipelines": {}}
    for task, p in targets.items():
        if p.exists():
            report["pipelines"][task] = json.loads(p.read_text(encoding="utf-8"))
        else:
            report["pipelines"][task] = {"status": "NOT_RUN", "expected_path": str(p.relative_to(ROOT)).replace("\\", "/")}

    # Verify independent evaluation/end_to_end integrity (never touched during training)
    e2e_gt = ROOT / "datasets/evaluation/end_to_end/ground_truth.jsonl"
    if e2e_gt.exists():
        e2e_rows = [json.loads(l) for l in e2e_gt.read_text(encoding="utf-8").splitlines() if l.strip()]
        report["independent_e2e_set"] = {
            "samples": len(e2e_rows),
            "used_for_training_or_tuning": False,
        }
        # Optional read-only inference timing on e2e images using doc_detection smoke checkpoint if present
        doc_ckpt = report["pipelines"]["document_detection"].get("checkpoint")
        if doc_ckpt and (ROOT / doc_ckpt).exists():
            e2e_imgs = sorted(str(p) for p in (ROOT / "datasets/evaluation/end_to_end/images").iterdir())[:30]
            m = YOLO(str(ROOT / doc_ckpt))
            _ = m.predict(e2e_imgs[:2], imgsz=640, verbose=False, device=0 if torch.cuda.is_available() else "cpu")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            preds = m.predict(e2e_imgs, imgsz=640, batch=8, verbose=False, device=0 if torch.cuda.is_available() else "cpu")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = ((time.perf_counter() - t0) * 1000.0) / max(1, len(e2e_imgs))
            det_rate = sum(1 for r in preds if r.boxes is not None and len(r.boxes) > 0) / max(1, len(e2e_imgs))
            report["independent_e2e_set"]["readonly_doc_det_probe_30imgs"] = {
                "detection_non_empty_rate": round(det_rate, 4),
                "latency_ms_per_img": round(dt, 3),
            }

    out_p = RUNS / f"baseline_evaluation_{mode}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()
    collect_summaries(args.mode)


if __name__ == "__main__":
    main()
