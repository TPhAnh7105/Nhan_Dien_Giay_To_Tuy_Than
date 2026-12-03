"""Generate dataset_manifest.json and dataset_registry.csv from dataset_audit.json."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "datasets" / "metadata"


DATASET_CATALOG = [
    {
        "id": "cccd_detection",
        "name": "CCCD Outer Card Detection (Front & Back, Real VN Only)",
        "doc_type": "cccd",
        "tasks": "Document Detection, Document Classification",
        "source": "https://universe.roboflow.com/phongtq/cccd-detection/dataset/21",
        "format": "YOLOv8 Detection (images/labels train/val/test)",
        "license": "CC BY 4.0",
        "local_path": "datasets/cccd/detection",
        "status": "AVAILABLE",
    },
    {
        "id": "cccd_classification",
        "name": "CCCD Front/Back Image Classification (Unified & Chirality-Clean)",
        "doc_type": "cccd",
        "tasks": "Document Classification",
        "source": "phongtq/cccd-detection + identitycard/vietnamese-card-0vvug + IDVNM MRZ backs",
        "format": "ImageFolder (train/val/test)",
        "license": "CC BY 4.0",
        "local_path": "datasets/cccd/classification",
        "status": "AVAILABLE",
    },
    {
        "id": "cccd_field_detection",
        "name": "CCCD Field & MRZ Detection (13 Fields + cccd_title + mrz)",
        "doc_type": "cccd",
        "tasks": "Field Detection, MRZ Detection",
        "source": "identitycard/vietnamese-card-0vvug + cccd-w1yci/vietnamese-card + passport-exn5h TD1 IDVNM",
        "format": "YOLOv8 Detection (images/labels train/val/test)",
        "license": "CC BY 4.0",
        "local_path": "datasets/cccd/field_detection",
        "status": "AVAILABLE",
    },
    {
        "id": "cccd_recognition",
        "name": "CCCD Cropped Field OCR Recognition (Multi-Engine Verified)",
        "doc_type": "cccd",
        "tasks": "Text Recognition",
        "source": "Verified upright non-mirrored crops from datasets/cccd/field_detection (VietOCR+EasyOCR QA)",
        "format": "images/{train,val,test} + labels/{train,val,test}.txt + gt.txt",
        "license": "CC BY 4.0",
        "local_path": "datasets/cccd/recognition",
        "status": "AVAILABLE",
    },
    {
        "id": "cccd_kie",
        "name": "VietNerm CCCD (BIO NER)",
        "doc_type": "cccd",
        "tasks": "Key Information Extraction",
        "source": "https://huggingface.co/datasets/ngocthanhdoan/vietnerm-cccd-dataset",
        "format": "JSONL (BIO NER)",
        "license": "MIT",
        "local_path": "datasets/cccd/kie",
        "status": "AVAILABLE",
    },
    {
        "id": "gplx_detection",
        "name": "GPLX Outer Card Document Detection",
        "doc_type": "gplx",
        "tasks": "Document Detection",
        "source": "https://universe.roboflow.com/cccd-w1yci/vietnamese-card (upgraded to outer card bounds)",
        "format": "YOLOv8 Detection (images/labels train/val/test)",
        "license": "CC BY 4.0",
        "local_path": "datasets/gplx/detection",
        "status": "AVAILABLE",
    },
    {
        "id": "gplx_field_detection",
        "name": "GPLX Field Detection (14 Fields + gplx_title)",
        "doc_type": "gplx",
        "tasks": "Field Detection",
        "source": "cccd-w1yci/vietnamese-card v2 + gplx-0rjag/gplx-detection-2jvk6 v5 (class swaps fixed)",
        "format": "YOLOv8 Detection (images/labels train/val/test)",
        "license": "CC BY 4.0",
        "local_path": "datasets/gplx/field_detection",
        "status": "AVAILABLE",
    },
    {
        "id": "gplx_segmentation",
        "name": "GPLX Outer Card Polygon Segmentation",
        "doc_type": "gplx",
        "tasks": "Document Segmentation",
        "source": "Derived from verified outer card boundaries in datasets/gplx/detection",
        "format": "YOLO Segmentation",
        "license": "CC BY 4.0",
        "local_path": "datasets/gplx/segmentation",
        "status": "AVAILABLE",
    },
    {
        "id": "gplx_corner_detection",
        "name": "GPLX Outer Card 4-Corner Keypoints",
        "doc_type": "gplx",
        "tasks": "Corner Detection",
        "source": "Derived from verified outer card boundaries in datasets/gplx/detection",
        "format": "YOLO Pose (4 keypoints TL,TR,BR,BL)",
        "license": "CC BY 4.0",
        "local_path": "datasets/gplx/corner_detection",
        "status": "AVAILABLE",
    },
    {
        "id": "gplx_recognition",
        "name": "GPLX Cropped Field OCR Recognition (Multi-Engine Verified)",
        "doc_type": "gplx",
        "tasks": "Text Recognition",
        "source": "Verified upright crops from datasets/gplx/field_detection (VietOCR+EasyOCR QA)",
        "format": "images/{train,val,test} + labels/{train,val,test}.txt + gt.txt",
        "license": "CC BY 4.0",
        "local_path": "datasets/gplx/recognition",
        "status": "AVAILABLE",
    },
    {
        "id": "gplx_kie",
        "name": "VietNerm GPLX (BIO NER, Casing Standardized)",
        "doc_type": "gplx",
        "tasks": "Key Information Extraction",
        "source": "https://huggingface.co/datasets/ngocthanhdoan/vietnerm-gplx-dataset",
        "format": "JSONL (BIO NER)",
        "license": "MIT",
        "local_path": "datasets/gplx/kie",
        "status": "AVAILABLE",
    },
    {
        "id": "bhyt_detection",
        "name": "BHYT Outer Card Document Detection",
        "doc_type": "bhyt",
        "tasks": "Document Detection",
        "source": "cccd-w1yci/bhyt_dataset v1 + vietnamese-card v2 (upgraded to outer card frame)",
        "format": "YOLOv8 Detection (images/labels train/val/test)",
        "license": "CC BY 4.0",
        "local_path": "datasets/bhyt/detection",
        "status": "AVAILABLE",
    },
    {
        "id": "bhyt_field_detection",
        "name": "BHYT Field Detection (8 Fields + bhyt_title, Rotation-Aligned)",
        "doc_type": "bhyt",
        "tasks": "Field Detection",
        "source": "cccd-w1yci/bhyt_dataset v1 + vietnamese-card v2 (0/90/180/270 boxes aligned)",
        "format": "YOLOv8 Detection (images/labels train/val/test)",
        "license": "CC BY 4.0",
        "local_path": "datasets/bhyt/field_detection",
        "status": "AVAILABLE",
    },
    {
        "id": "bhyt_segmentation",
        "name": "BHYT Outer Card Polygon Segmentation",
        "doc_type": "bhyt",
        "tasks": "Document Segmentation",
        "source": "Derived from verified outer card boundaries in datasets/bhyt/detection",
        "format": "YOLO Segmentation",
        "license": "CC BY 4.0",
        "local_path": "datasets/bhyt/segmentation",
        "status": "AVAILABLE",
    },
    {
        "id": "bhyt_corner_detection",
        "name": "BHYT Outer Card 4-Corner Keypoints",
        "doc_type": "bhyt",
        "tasks": "Corner Detection",
        "source": "Derived from verified outer card boundaries in datasets/bhyt/detection",
        "format": "YOLO Pose (4 keypoints TL,TR,BR,BL)",
        "license": "CC BY 4.0",
        "local_path": "datasets/bhyt/corner_detection",
        "status": "AVAILABLE",
    },
    {
        "id": "bhyt_recognition",
        "name": "BHYT Cropped Field OCR Recognition (Multi-Engine Verified)",
        "doc_type": "bhyt",
        "tasks": "Text Recognition",
        "source": "Verified deskewed crops from datasets/bhyt/field_detection (VietOCR+EasyOCR QA)",
        "format": "images/{train,val,test} + labels/{train,val,test}.txt + gt.txt",
        "license": "CC BY 4.0",
        "local_path": "datasets/bhyt/recognition",
        "status": "AVAILABLE",
    },
    {
        "id": "bhyt_kie",
        "name": "Synthetic Vietnamese BHYT BIO NER",
        "doc_type": "bhyt",
        "tasks": "Key Information Extraction (Synthetic)",
        "source": "Project-generated fictional synthetic BHYT text (scripts/data/integrate_p0_p2.py)",
        "format": "JSONL (BIO NER, synthetic)",
        "license": "MIT",
        "local_path": "datasets/bhyt/kie",
        "status": "SYNTHETIC",
    },
    {
        "id": "hc_detection",
        "name": "Passport Page Detection (International + Synthetic Seg)",
        "doc_type": "hc",
        "tasks": "Document Detection",
        "source": "UniqueData/generated-passports-segmentation + trainid/passport-detection-vvcwn + phiphi-20ww6/passport-page-mrz-detection",
        "format": "YOLOv8 Detection (images/labels train/val/test)",
        "license": "CC BY 4.0 / CC BY-NC-ND 4.0",
        "local_path": "datasets/hc/detection",
        "status": "AVAILABLE",
    },
    {
        "id": "hc_classification",
        "name": "Passport Origin Classification (VN vs International)",
        "doc_type": "hc",
        "tasks": "Document Classification",
        "source": "khoaliamle/Synthetic-Passport-Dataset + UniqueData VN + trainid + phiphi + sizhkhy + arnaudstiegler US test shard",
        "format": "ImageFolder (train/val/test)",
        "license": "MIT / CC BY 4.0 / Apache-2.0 / CC BY-NC-ND 4.0",
        "local_path": "datasets/hc/classification",
        "status": "AVAILABLE",
    },
    {
        "id": "hc_field_detection",
        "name": "Passport Field & MRZ Detection (VN Synthetic + Intl MRZ)",
        "doc_type": "hc",
        "tasks": "Field Detection, MRZ Detection",
        "source": "khoaliamle/Synthetic-Passport-Dataset + phiphi-20ww6/passport-page-mrz-detection + passport-exn5h/mrz-detection-29c4e-d5trv",
        "format": "YOLOv8 Detection + JSONL transcriptions",
        "license": "MIT / CC BY 4.0",
        "local_path": "datasets/hc/field_detection",
        "status": "AVAILABLE",
    },
    {
        "id": "hc_segmentation",
        "name": "Passport Segmentation",
        "doc_type": "hc",
        "tasks": "Document Segmentation / Perspective Correction",
        "source": "https://huggingface.co/datasets/UniqueData/generated-passports-segmentation",
        "format": "YOLO Segmentation",
        "license": "CC BY-NC-ND 4.0",
        "local_path": "datasets/hc/segmentation",
        "status": "AVAILABLE",
    },
    {
        "id": "hc_corner_detection",
        "name": "Passport 4-Corner Pose",
        "doc_type": "hc",
        "tasks": "Corner Detection, Perspective Correction",
        "source": "https://huggingface.co/datasets/UniqueData/generated-passports-segmentation",
        "format": "YOLO Pose (4 keypoints)",
        "license": "CC BY-NC-ND 4.0",
        "local_path": "datasets/hc/corner_detection",
        "status": "AVAILABLE",
    },
    {
        "id": "hc_recognition",
        "name": "Passport OCR Recognition (VN Fields + MRZ + Intl Entity Words)",
        "doc_type": "hc",
        "tasks": "Text Recognition (Passport + MRZ)",
        "source": "khoaliamle/Synthetic-Passport-Dataset + UniqueData MRZ + sizhkhy/passports",
        "format": "Image crops + gt_all.txt / vietnamese_gt.txt / international_gt.txt / gt.txt",
        "license": "MIT / CC BY-NC-ND 4.0",
        "local_path": "datasets/hc/recognition",
        "status": "AVAILABLE",
    },
    {
        "id": "hc_kie",
        "name": "Passport BIO NER (VN Synthetic + Intl sizhkhy + Intl US Synthetic)",
        "doc_type": "hc",
        "tasks": "Key Information Extraction",
        "source": "Synthetic VN NER + khoaliamle + sizhkhy/passports + arnaudstiegler/synthetic_us_passports_easy (test shard)",
        "format": "JSONL (BIO NER)",
        "license": "MIT / Apache-2.0",
        "local_path": "datasets/hc/kie",
        "status": "AVAILABLE",
    },
    {
        "id": "vintext",
        "name": "VinText (Shared Vietnamese OCR)",
        "doc_type": "shared",
        "tasks": "Text Detection, Text Recognition",
        "source": "https://github.com/VinAIResearch/dict-guided (SEACrowd/vintext)",
        "format": "ICDAR/PaddleOCR det + 42,868 word crops & gt.txt",
        "license": "AGPL-3.0",
        "local_path": "datasets/shared/vintext",
        "status": "AVAILABLE",
    },
    {
        "id": "midv500_segmentation",
        "name": "MIDV-500 HF Segmentation Subset",
        "doc_type": "shared",
        "tasks": "Document Segmentation (foreign IDs)",
        "source": "Hugging Face Parquet (MIDV-500 subset)",
        "format": "YOLO Segmentation",
        "license": "MIT",
        "local_path": "datasets/shared/midv500/segmentation",
        "status": "AVAILABLE",
    },
    {
        "id": "midv500_corner_detection",
        "name": "MIDV-500 HF Exact 4-Corner Pose",
        "doc_type": "shared",
        "tasks": "Corner Detection, Perspective Correction",
        "source": "Hugging Face Parquet (MIDV-500 subset)",
        "format": "YOLO Pose (4 keypoints)",
        "license": "MIT",
        "local_path": "datasets/shared/midv500/corner_detection",
        "status": "AVAILABLE",
    },
    {
        "id": "shared_foreign_id_seg",
        "name": "Foreign ID Card Segmentation Reference (Taiwan ROC ID)",
        "doc_type": "shared",
        "tasks": "Document Segmentation (foreign IDs)",
        "source": "https://universe.roboflow.com/idcard-vuoth/id_card_segment/dataset/2",
        "format": "YOLO Segmentation (taiwan_id_front, taiwan_id_back)",
        "license": "CC BY 4.0",
        "local_path": "datasets/shared/foreign_id_seg",
        "status": "AVAILABLE",
    },
    {
        "id": "shared_corner_detection",
        "name": "Card & Document 4-Corner Keypoint Benchmark",
        "doc_type": "shared",
        "tasks": "Corner Detection, Perspective Correction",
        "source": "colins-workspace/card-corner-keypoint + mapo80/DocCornerDataset (test shard 0)",
        "format": "YOLO Pose (4 keypoints TL,TR,BR,BL)",
        "license": "CC BY 4.0 / Research use only",
        "local_path": "datasets/shared/corner_detection",
        "status": "AVAILABLE",
    },
    {
        "id": "shared_orientation",
        "name": "Document Orientation Classification (0/90/180/270)",
        "doc_type": "shared",
        "tasks": "Orientation Classification",
        "source": "Group-split rotations of verified upright BHYT, HC, and Synthetic Mockups",
        "format": "ImageFolder (train/val/test)",
        "license": "CC BY 4.0 / MIT",
        "local_path": "datasets/shared/orientation",
        "status": "AVAILABLE",
    },
    {
        "id": "synthetic_mockups_detection",
        "name": "Watermarked Vietnamese ID Mockups (Detection/Seg/Pose/Cls)",
        "doc_type": "shared",
        "tasks": "Prototype Detection, Classification, Segmentation, Corner Detection",
        "source": "Project-generated (scripts/data/generate_synthetic_docs.py)",
        "format": "YOLOv8 Det / Seg / Pose / ImageFolder",
        "license": "MIT",
        "local_path": "datasets/shared/synthetic_mockups",
        "status": "SYNTHETIC",
    },
    {
        "id": "synthetic_mockups_kie",
        "name": "Synthetic CanCuoc & CMND BIO NER",
        "doc_type": "shared",
        "tasks": "Key Information Extraction",
        "source": "Project-generated (scripts/data/generate_synthetic_docs.py)",
        "format": "JSONL (BIO NER)",
        "license": "MIT",
        "local_path": "datasets/shared/synthetic_mockups/kie",
        "status": "SYNTHETIC",
    },
    {
        "id": "end_to_end",
        "name": "End-to-End Evaluation Stress-Test Set (30 x 4 Doc Types)",
        "doc_type": "evaluation",
        "tasks": "End-to-End Evaluation",
        "source": "Project-generated independent stress-test samples (blur/tilt/low-light/glare/textured_bg)",
        "format": "JPG + JSONL (120 samples)",
        "license": "MIT",
        "local_path": "datasets/evaluation/end_to_end",
        "status": "SYNTHETIC",
    },
]


def main() -> None:
    audit_file = META / "dataset_audit.json"
    audit = json.loads(audit_file.read_text(encoding="utf-8")) if audit_file.exists() else {"datasets": {}}
    ds_audit = audit.get("datasets", {})

    manifest = {"datasets": []}
    for item in DATASET_CATALOG:
        a = ds_audit.get(item["id"], {})
        samples = (
            a.get("total_images")
            or a.get("total_with_extra")
            or a.get("total_samples")
            or a.get("total_unlabeled_crops")
            or a.get("box_crop_images")
            or 0
        )
        size_mb = a.get("size_mb", 0.0)
        entry = {**item, "samples": samples, "size_mb": size_mb, "audit": a}
        manifest["datasets"].append(entry)

    (META / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = META / "dataset_registry.csv"
    fieldnames = ["id", "name", "doc_type", "tasks", "source", "samples", "size_mb", "format", "license", "local_path", "status"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in manifest["datasets"]:
            writer.writerow({k: row[k] for k in fieldnames})

    print(f"Manifest written: {META / 'dataset_manifest.json'}")
    print(f"Registry written: {csv_path}")


if __name__ == "__main__":
    main()
