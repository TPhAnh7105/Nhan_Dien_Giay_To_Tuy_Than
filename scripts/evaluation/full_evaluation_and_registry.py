"""Phase 5 Full Evaluation, Error Analysis & Model Registry Builder (Sections 6, 7, 9).

Aggregates trained model summaries across all 7 models & experiments:
  1. YOLOv8n Document Detection
  2. YOLOv8n-cls Document Classification
  3. YOLOv8n-pose Corner Detection
  4. YOLOv8n-cls Orientation Classification (+ val_stress)
  5. YOLOv8s Field Detection
  6. VietOCR Text Recognition (pretrained vs mixed_non_pseudo vs domain_vn_id)
  7. PhoBERT KIE/NER (real_only vs real_plus_synthetic vs rule_regex baseline)

Generates:
- runs/full_training_summary.json
- runs/model_comparison.csv
- runs/error_analysis.json
- models/<task>/model_card.json (referencing runs/ checkpoints without weight duplication)
- models/model_registry.json
"""

import csv
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
MODELS = ROOT / "models"
TDATA = ROOT / "training_data"
META = TDATA / "metadata"


def sha256_file_or_dir(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_file():
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file():
                h.update(p.name.encode("utf-8"))
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        h.update(chunk)
        return h.hexdigest()
    return ""


def get_dependencies() -> Dict[str, str]:
    deps = {}
    for pkg in ["torch", "ultralytics", "transformers", "vietocr", "cv2", "PIL"]:
        try:
            m = importlib.import_module(pkg)
            deps[pkg] = str(getattr(m, "__version__", "installed"))
        except Exception:
            deps[pkg] = "unknown"
    return deps


def load_json_if_exists(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main() -> None:
    freeze = load_json_if_exists(META / "dataset_freeze_v1.json")
    dataset_version = freeze.get("version", "phase5_freeze_v1")
    deps = get_dependencies()

    # Load all training runs
    summaries = {
        "document_detection": load_json_if_exists(RUNS / "document_detection/yolov8n_baseline/full_summary.json"),
        "document_classification": load_json_if_exists(RUNS / "document_classification/yolov8n_cls_baseline/full_summary.json"),
        "corner_detection": load_json_if_exists(RUNS / "corner_detection/yolov8n_pose_baseline/full_summary.json"),
        "orientation": load_json_if_exists(RUNS / "orientation/yolov8n_cls_baseline/full_summary.json"),
        "field_detection": load_json_if_exists(RUNS / "field_detection/yolov8s_baseline/full_summary.json"),
        "text_recognition_pretrained": load_json_if_exists(RUNS / "text_recognition/pretrained/full_summary.json"),
        "text_recognition_mixed_non_pseudo": load_json_if_exists(RUNS / "text_recognition/mixed_non_pseudo/full_summary.json"),
        "text_recognition_domain_vn_id": load_json_if_exists(RUNS / "text_recognition/domain_vn_id/full_summary.json"),
        "kie_rule_regex": load_json_if_exists(RUNS / "kie/rule_regex/full_summary.json"),
        "kie_real_only": load_json_if_exists(RUNS / "kie/real_only/full_summary.json"),
        "kie_real_plus_synthetic": load_json_if_exists(RUNS / "kie/real_plus_synthetic/full_summary.json"),
    }

    # Load smoke summaries too for comparison
    smoke_baseline = load_json_if_exists(RUNS / "baseline_evaluation_smoke.json").get("pipelines", {})

    # -----------------------------------------------------------------------
    # 1. runs/model_comparison.csv
    # -----------------------------------------------------------------------
    comp_rows: List[Dict[str, Any]] = []

    def add_row(task: str, stage: str, model_name: str, val_metric: str, val_score: Any, test_score: Any, lat_ms: Any, vram_mb: Any, size_mb: Any, train_s: Any) -> None:
        comp_rows.append({
            "task": task,
            "stage": stage,
            "model": model_name,
            "primary_metric": val_metric,
            "val_score": val_score,
            "test_score": test_score,
            "latency_ms": lat_ms,
            "peak_vram_mb": vram_mb,
            "model_size_mb": size_mb,
            "train_seconds": train_s,
        })

    # Smoke rows
    for k, sm in smoke_baseline.items():
        if not sm:
            continue
        if k in {"document_detection", "field_detection"}:
            vs = sm.get("val_results", {}).get("metrics/mAP50(B)")
            lat = sm.get("extra_metrics", {}).get("latency_ms_per_img")
            mn = "mAP@50"
        elif k == "corner_detection":
            vs = sm.get("val_results", {}).get("metrics/mAP50(P)")
            lat = sm.get("extra_metrics", {}).get("latency_ms_per_img")
            mn = "Pose mAP@50"
        elif k == "orientation":
            vs = sm.get("val_results", {}).get("metrics/accuracy_top1")
            lat = sm.get("extra_metrics", {}).get("latency_ms_per_img")
            mn = "Top1 Acc"
        elif k == "text_recognition":
            vs = sm.get("final_metrics", {}).get("cer")
            lat = sm.get("final_metrics", {}).get("latency_ms_per_img")
            mn = "CER"
        else:
            vs = sm.get("final_metrics", {}).get("f1")
            lat = sm.get("final_metrics", {}).get("latency_ms_per_sample")
            mn = "Entity F1"
        add_row(k, "smoke_2ep", sm.get("model", ""), mn, vs, "-", lat, "-", "-", sm.get("train_seconds"))

    # Full YOLO rows
    for task_key, mn in [
        ("document_detection", "mAP@50"),
        ("document_classification", "Accuracy"),
        ("corner_detection", "Pose mAP@50"),
        ("orientation", "Accuracy"),
        ("field_detection", "mAP@50"),
    ]:
        s = summaries[task_key]
        if not s:
            continue
        vm, tm = s.get("val_metrics", {}), s.get("test_metrics", {})
        if task_key in {"document_classification", "orientation"}:
            vs, ts_v = vm.get("accuracy"), tm.get("accuracy")
            lat = tm.get("latency_ms_per_img") or vm.get("latency_ms_per_img")
        elif task_key == "corner_detection":
            vs = vm.get("results_dict", {}).get("metrics/mAP50(P)")
            ts_v = tm.get("results_dict", {}).get("metrics/mAP50(P)")
            lat = tm.get("latency_ms_per_img") or vm.get("latency_ms_per_img")
        else:
            vs = vm.get("results_dict", {}).get("metrics/mAP50(B)")
            ts_v = tm.get("results_dict", {}).get("metrics/mAP50(B)")
            lat = tm.get("latency_ms_per_img") or vm.get("latency_ms_per_img")
        add_row(task_key, "full_train", s.get("model"), mn, vs, ts_v, lat, s.get("peak_vram_mb"), s.get("model_size_mb"), s.get("train_seconds"))

    # OCR experiments
    for exp_key, stg in [
        ("text_recognition_pretrained", "pretrained"),
        ("text_recognition_mixed_non_pseudo", "full_mixed_non_pseudo"),
        ("text_recognition_domain_vn_id", "full_domain_vn_id"),
    ]:
        s = summaries[exp_key]
        if not s:
            continue
        vo = s.get("val_metrics", {}).get("overall", {})
        to = s.get("test_id_card_metrics", {}).get("overall", {})
        add_row("text_recognition", stg, s.get("model"), "CER", vo.get("cer"), to.get("cer"), to.get("latency_ms_per_img") or vo.get("latency_ms_per_img"), s.get("peak_vram_mb", 0), s.get("model_size_mb", "-"), s.get("train_seconds", 0))

    # KIE experiments
    for exp_key, stg, mn_lbl in [
        ("kie_rule_regex", "rule_regex_baseline", "Entity F1"),
        ("kie_real_only", "full_real_only", "Entity F1"),
        ("kie_real_plus_synthetic", "full_real_plus_syn", "Entity F1"),
    ]:
        s = summaries[exp_key]
        if not s:
            continue
        vm, tm = s.get("val_metrics", {}), s.get("test_metrics", {})
        add_row("kie", stg, s.get("model", "Rule+Regex"), mn_lbl, vm.get("f1"), tm.get("f1"), tm.get("latency_ms_per_sample") or vm.get("latency_ms_per_sample"), s.get("peak_vram_mb", 0), s.get("model_size_mb", 0), s.get("train_seconds", 0))

    csv_p = RUNS / "model_comparison.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "stage", "model", "primary_metric", "val_score", "test_score", "latency_ms", "peak_vram_mb", "model_size_mb", "train_seconds"])
        w.writeheader()
        w.writerows(comp_rows)

    # -----------------------------------------------------------------------
    # 2. runs/error_analysis.json
    # -----------------------------------------------------------------------
    err_report = {}
    for k, s in summaries.items():
        if not s:
            continue
        vm = s.get("val_metrics", {})
        tm = s.get("test_metrics") or s.get("test_id_card_metrics") or {}
        err_report[k] = {
            "val_failed_count": vm.get("failed_count"),
            "val_failed_samples": vm.get("failed_samples") or vm.get("failed_samples_no_pii", []),
            "test_failed_count": tm.get("failed_count"),
            "test_failed_samples": tm.get("failed_samples") or tm.get("failed_samples_no_pii", []),
            "per_class_or_source_val": vm.get("per_class") or vm.get("per_source") or vm.get("per_entity") or {},
            "per_class_or_source_test": tm.get("per_class") or tm.get("per_source") or tm.get("per_entity") or {},
        }
    (RUNS / "error_analysis.json").write_text(json.dumps(err_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # -----------------------------------------------------------------------
    # 3. runs/full_training_summary.json
    # -----------------------------------------------------------------------
    (RUNS / "full_training_summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")

    # -----------------------------------------------------------------------
    # 4. models/<task>/model_card.json + models/model_registry.json
    # -----------------------------------------------------------------------
    # Pick best OCR & best KIE experiments cleanly by validation primary metric
    ocr_cands = [k for k in ["text_recognition_domain_vn_id", "text_recognition_mixed_non_pseudo", "text_recognition_pretrained"] if summaries[k]]
    best_ocr_key = min(ocr_cands, key=lambda k: summaries[k].get("val_metrics", {}).get("overall", {}).get("cer", 9.9)) if ocr_cands else ""
    kie_cands = [k for k in ["kie_real_plus_synthetic", "kie_real_only", "kie_rule_regex"] if summaries[k]]
    best_kie_key = max(kie_cands, key=lambda k: summaries[k].get("val_metrics", {}).get("f1", -1.0)) if kie_cands else ""

    registry_specs = [
        ("document_detection", "document_detection", "configs/training/doc_detection.yaml", "training_data/document_detection/data.yaml", {"resize": "640x640 RGB letterbox /255"}, "YOLOv8 Boxes [cccd_front, cccd_back, gplx, bhyt, passport_info_page]"),
        ("document_classification", "document_classification", "configs/training/doc_classification.yaml", "training_data/document_classification/class_distribution.json", {"resize": "320x320 RGB center/crop /255"}, "6 classes probs [cccd_front, cccd_back, gplx, bhyt, vn_passport, intl_passport]"),
        ("corner_detection", "corner_detection", "configs/training/corner_detection.yaml", "training_data/corner_detection/data.yaml", {"resize": "640x640 RGB letterbox /255"}, "BBox + 4 keypoints [TL, TR, BR, BL] normalized [0..1]"),
        ("orientation", "orientation", "configs/training/orientation_cls.yaml", "training_data/orientation/metadata.json", {"resize": "320x320 RGB /255"}, "CW rotation label {0, 90, 180, 270}"),
        ("field_detection", "field_detection", "configs/training/field_detection.yaml", "training_data/field_detection/data.yaml", {"resize": "640x640 RGB letterbox /255"}, "YOLOv8 Boxes across 27 canonical Vietnamese ID & passport field classes"),
        ("text_recognition", best_ocr_key, "configs/training/vietocr_recognition.yaml", "vietocr vgg_transformer default vocab", {"height": 32, "min_width": 32, "max_width": 512, "rgb_norm": "/255"}, "Decoded UTF-8 NFC text string"),
        ("kie", best_kie_key, "configs/training/phobert_kie.yaml", "training_data/kie/labels.json", {"tokenizer": "vinai/phobert-base", "max_length": 256}, "31 BIO NER tags over 15 canonical entity types"),
    ]

    registry: Dict[str, Any] = {"dataset_version": dataset_version, "dependencies": deps, "models": {}}
    for task_dir_name, sum_key, cfg_rel, schema_ref, preproc, out_schema in registry_specs:
        task_dir = MODELS / task_dir_name
        task_dir.mkdir(parents=True, exist_ok=True)
        s = summaries.get(sum_key, {}) if sum_key else {}
        ckpt_rel = s.get("checkpoint_best") or s.get("checkpoint") or ""
        last_rel = s.get("checkpoint_last") or ""
        ckpt_abs = (ROOT / ckpt_rel) if ckpt_rel and not Path(ckpt_rel).is_absolute() else (Path(ckpt_rel) if ckpt_rel else None)
        checksum = sha256_file_or_dir(ckpt_abs) if ckpt_abs and ckpt_abs.exists() else ""

        card = {
            "task": task_dir_name,
            "selected_experiment": sum_key,
            "model_architecture": s.get("model", ""),
            "best_checkpoint_ref": ckpt_rel,
            "last_checkpoint_ref": last_rel,
            "checkpoint_sha256": checksum,
            "config_path": cfg_rel,
            "dataset_version": dataset_version,
            "class_mapping_or_vocab": schema_ref,
            "input_preprocessing": preproc,
            "output_schema": out_schema,
            "training_seed": s.get("seed", 42),
            "best_epoch": s.get("best_epoch"),
            "model_size_mb": s.get("model_size_mb"),
            "peak_vram_mb": s.get("peak_vram_mb"),
            "train_seconds": s.get("train_seconds"),
            "val_metrics_summary": s.get("val_metrics", {}),
            "test_metrics_summary": s.get("test_metrics") or s.get("test_id_card_metrics") or {},
            "val_stress_metrics": s.get("val_stress_metrics", {}),
            "dependencies": deps,
        }
        (task_dir / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
        registry["models"][task_dir_name] = {
            "model_card": f"models/{task_dir_name}/model_card.json",
            "best_checkpoint_ref": ckpt_rel,
            "checkpoint_sha256": checksum,
            "model_architecture": s.get("model", ""),
            "best_epoch": s.get("best_epoch"),
            "model_size_mb": s.get("model_size_mb"),
        }

    (MODELS / "model_registry.json").write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote runs/full_training_summary.json, runs/model_comparison.csv, runs/error_analysis.json, models/model_registry.json")


if __name__ == "__main__":
    main()
