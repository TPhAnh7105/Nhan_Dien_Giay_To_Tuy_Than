# NhanDienGiayTo – Tài liệu Tổng hợp Dự án, Dataset, Gán nhãn & Kiểm định Chất lượng

Tài liệu hợp nhất toàn bộ thông tin dự án, cấu trúc dữ liệu, thu thập bổ sung (P0–P2), quy trình gán nhãn/hiệu chỉnh nhiều vòng (Pass 1–4), kiểm tra nhất quán chéo, chống rò rỉ dữ liệu, dọn dẹp workspace và đánh giá mức độ sẵn sàng huấn luyện (`Training Readiness`) cho hệ thống nhận dạng và trích xuất thông tin giấy tờ tùy thân Việt Nam (`cccd`, `gplx`, `bhyt`, `hc`, `shared`, `evaluation`).

---

## Mục lục

1. [Tổng quan dự án & Trạng thái hiện tại](#1-tổng-quan-dự-án--trạng-thái-hiện-tại)
2. [Cấu trúc thư mục & Script quản lý dữ liệu](#2-cấu-trúc-thư-mục--script-quản-lý-dữ-liệu)
3. [Bảng tổng hợp toàn bộ 34 Dataset chính thức](#3-bảng-tổng-hợp-toàn-bộ-34-dataset-chính-thức)
4. [Ma trận bao phủ theo Loại giấy tờ × Tác vụ](#4-ma-trận-bao-phủ-theo-loại-giấy-tờ--tác-vụ)
5. [Thu thập & Tích hợp dữ liệu bổ sung (P0–P2, < 500 MB)](#5-thu-thập--tích-hợp-dữ-liệu-bổ-sung-p0p2--500-mb)
6. [Quy trình Gán nhãn, Hiệu chỉnh & Kiểm định Đa vòng (Pass 1–4)](#6-quy-trình-gán-nhãn-hiệu-chỉnh--kiểm-định-đa-vòng-pass-14)
7. [Kiểm định Nhất quán Chéo Giữa Các Task](#7-kiểm-định-nhất-quán-chéo-giữa-các-task)
8. [Kiểm tra Data Leakage & Trùng lặp (SHA-256 + Dihedral dHash)](#8-kiểm-tra-data-leakage--trùng-lặp-sha-256--dihedral-dhash)
9. [Đánh giá Mức độ Sẵn sàng Huấn luyện (`TRAINING READINESS`)](#9-đánh-giá-mức-độ-sẵn-sàng-huấn-luyện-training-readiness)
10. [Dataset bị từ chối / Khoảng trống còn tồn tại](#10-dataset-bị-từ-chối--khoảng-trống-còn-tồn-tại)
11. [Nhật ký Dọn dẹp & Lịch sử các đợt xử lý](#11-nhật-ký-dọn-dẹp--lịch-sử-các-đợt-xử-lý)
12. [Phase 4 – Training Preparation & Model Baseline](#12-phase-4--training-preparation--model-baseline)
13. [Phase 5 – Full Model Training, Evaluation & Optimization](#13-phase-5--full-model-training-evaluation--optimization)

---

## 1. Tổng quan dự án & Trạng thái hiện tại

Dự án **NhanDienGiayTo** phục vụ bài toán nhận dạng và trích xuất thông tin cho 4 nhóm giấy tờ chính:
- `cccd`: Căn cước công dân / Thẻ căn cước / Chứng minh nhân dân (`100%` CCCD Việt Nam sau khi tách thẻ Đài Loan).
- `gplx`: Giấy phép lái xe.
- `bhyt`: Thẻ bảo hiểm y tế.
- `hc`: Hộ chiếu (`vn_passport` & `intl_passport`).
- `shared` & `evaluation`: Dữ liệu dùng chung (`vintext`, `midv500`, `foreign_id_seg`, `corner_detection`, `orientation`, `synthetic_mockups`) và bộ đánh giá độc lập (`evaluation/end_to_end`).

**Số liệu tổng kết sau khi hoàn tất Data Collection, QA Annotation & Phase 4 Training Preparation:**
- **Tổng dung lượng vật lý duy nhất (`datasets/`):** **`2,374.87 MB`** (unique physical inode bytes; trong đó `vintext` hiện hữu chiếm `1,164.69 MB`).
- **Dung lượng phát sinh thêm cho [`training_data/`](training_data/):** **`132.88 MB`** (metadata, nhãn chuẩn hóa, manifest và ảnh audit trực quan; **63,176** ảnh được ánh xạ qua OS hardlinks với **`0`** bản sao ảnh dư thừa; đĩa còn trống `18.94 GB`).
- **Số mục đã kiểm định (`datasets/`):** **`35`** mục trong [`datasets/metadata/dataset_audit.json`](datasets/metadata/dataset_audit.json) (**`34`** bản ghi hợp nhất trong [`datasets/metadata/dataset_registry.csv`](datasets/metadata/dataset_registry.csv)).
- **Trạng thái Readiness (33 mục đánh giá chi tiết):** **`23 READY`**, **`10 PARTIAL`**, **`0 NOT_READY`**.
- **Global Split Manifest (Phase 4):** **`75,206`** bản ghi / **`14,864`** nhóm liên kết (`0` rò rỉ split chéo nhóm; `0` trùng lặp với `evaluation/end_to_end`).
- **Smoke Test Baseline trên GPU (`RTX 3050 Laptop 4.00 GB VRAM`, CUDA `12.6`, AMP FP16):** Cả **6/6** pipeline (`YOLOv8n Doc Det`, `YOLOv8n-pose Corner`, `YOLOv8n-cls Orientation`, `YOLOv8s Field Det`, `VietOCR`, `PhoBERT KIE`) đều đã vượt qua smoke test và xuất báo cáo tại [`runs/baseline_evaluation_smoke.json`](runs/baseline_evaluation_smoke.json).
- **OCR Recognition hoàn chỉnh:** **`5,137`** ảnh crop có transcription kiểm chéo đa động cơ trên GPU CUDA (`cccd: 1,648`, `gplx: 1,598`, `bhyt: 1,891`) + **`2,654`** dòng GT trong `hc/recognition` (`80` line crops MRZ đúng thứ tự `ytl` + `1,281` trường VN + `1,293` entity words quốc tế); trong `training_data/text_recognition` giữ **`49,378`** mẫu sạch (tách riêng **`1,629`** mẫu `needs_review/` và loại **`1,281`** mẫu `khoaliamle` lỗi).
- **Chất lượng hình học & KIE:** `1,547/1,547` polygon Shapely hợp lệ (`0` đỉnh trùng, `0` tự giao cắt); `2,402/2,402` quad 4-corner đúng thứ tự `TL,TR,BR,BL` và qua kiểm tra biến đổi phối cảnh `cv2.getPerspectiveTransform`; `7,313` mẫu KIE gốc (`58,889` entities) đạt `0` lỗi BIO transition (`training_data/kie` hợp nhất `6,300` mẫu sạch gồm `4,000` real + `2,300` synthetic).
- **Chống rò rỉ dữ liệu (`10,292` ảnh kiểm tra chéo `datasets/` + `67,011` ảnh duy nhất trong `training_data/`):** **`0`** rò rỉ `SHA-256` chéo giữa các task/split; **`0`** trùng lặp với `evaluation/end_to_end` (`min 256-bit dHash = 16 bits`).

---

## 2. Cấu trúc thư mục & Script quản lý dữ liệu

### 2.1. Cấu trúc `datasets/`

```text
datasets/
├── cccd/
│   ├── detection/            # YOLOv8 Det: 471 ảnh outer card (100% Real VN CCCD)
│   ├── classification/       # ImageFolder: 1,700 ảnh (cccd_front: 988, cccd_back: 712)
│   ├── field_detection/      # YOLOv8 Det: 1,677 ảnh (15 cls: 13 fields + cccd_title + mrz)
│   ├── recognition/          # 1,648 ảnh crop có nhãn (images/train|val|test + gt.txt; 609 needs_review)
│   └── kie/                  # 2,000 mẫu BIO NER (train/test JSONL)
├── gplx/
│   ├── detection/            # YOLOv8 Det: 336 ảnh outer card
│   ├── field_detection/      # YOLOv8 Det: 379 ảnh (15 cls incl. gplx_title)
│   ├── segmentation/         # YOLOv8 Seg: 336 polygon khung thẻ
│   ├── corner_detection/     # YOLOv8 Pose: 336 ảnh 4-corner TL/TR/BR/BL
│   ├── recognition/          # 1,598 ảnh crop có nhãn (images/train|val|test + gt.txt; 655 needs_review)
│   └── kie/                  # 2,000 mẫu BIO NER chuẩn hóa 12 labels
├── bhyt/
│   ├── detection/            # YOLOv8 Det: 546 ảnh outer card
│   ├── field_detection/      # YOLOv8 Det: 546 ảnh (9 cls, xoay đồng bộ 0/90/180/270)
│   ├── segmentation/         # YOLOv8 Seg: 546 polygon khung thẻ
│   ├── corner_detection/     # YOLOv8 Pose: 546 ảnh 4-corner TL/TR/BR/BL
│   ├── recognition/          # 1,891 ảnh crop có nhãn (images/train|val|test + gt.txt; 365 needs_review)
│   └── kie/                  # 2,000 mẫu BIO NER tổng hợp (SYNTHETIC, PII hư cấu)
├── hc/
│   ├── detection/            # YOLOv8 Det: 157 ảnh (passport_info_page)
│   ├── classification/       # ImageFolder: 481 ảnh (vn_passport: 164, intl_passport: 317)
│   ├── segmentation/         # YOLOv8 Seg: 22 ảnh
│   ├── corner_detection/     # YOLOv8 Pose: 22 ảnh (TL/TR/BR/BL)
│   ├── field_detection/      # YOLOv8 Det: 276 ảnh (144 VN syn + 132 passport MRZ)
│   ├── recognition/          # 2,654 dòng GT (80 MRZ line crops + 1,281 VN + 1,293 Intl)
│   └── kie/                  # 713 mẫu BIO NER (VN & international/)
├── shared/
│   ├── vintext/              # 2,000 ảnh + 42,868 word crops tiếng Việt
│   ├── midv500/              # Segmentation (297) & Corner Pose (282 đã sửa 4 góc trùng)
│   ├── foreign_id_seg/       # 108 thẻ Đài Loan tách khỏi CCCD làm tham chiếu thẻ ngoại
│   ├── corner_detection/     # YOLOv8 Pose: 976 ảnh 4-corner benchmark
│   ├── orientation/          # ImageFolder: 3,512 ảnh (0/90/180/270 từ 878 ảnh nguồn 0°)
│   └── synthetic_mockups/    # 240 ảnh mockup có watermark + 600 KIE (SYNTHETIC)
├── evaluation/
│   └── end_to_end/           # 120 ảnh stress-test tổng hợp (30 x 4 loại giấy tờ) + ground_truth.jsonl
└── metadata/
    ├── class_mapping.json
    ├── dataset_audit.json
    ├── dataset_manifest.json
    ├── dataset_registry.csv
    └── annotation_audit.json
```

**Lưu ý kỹ thuật sử dụng dữ liệu:**
1. Toàn bộ `21` file `data.yaml` dùng đường dẫn tương đối (`path: .`) để đảm bảo tính di động khi huấn luyện.
2. Các tập gắn `SYNTHETIC` (`bhyt/kie`, `shared/synthetic_mockups`, `hc/field_detection` tiền tố `vpassport_*`, `evaluation/end_to_end`) chứa thông tin hư cấu, được tách riêng và gắn cờ `"is_synthetic": true`.
3. `shared/synthetic_mockups/` giữ nguyên watermark nghiên cứu tiếng Việt (`MẪU NGHIÊN CỨU - KHÔNG CÓ GIÁ TRỊ PHÁP LÝ`, MIT license).
4. Các mẫu chưa đạt đồng thuận OCR được tách riêng vào `datasets/<doc>/recognition/needs_review/` và không nằm trong `gt.txt` hay `images/{train,val,test}`.

### 2.2. Hệ thống Script (`scripts/data/`)

- [`scripts/data/download_datasets.py`](scripts/data/download_datasets.py): Tải dữ liệu qua Roboflow API (đọc `ROBOFLOW_API_KEY` từ `.env`) và Hugging Face.
- [`scripts/data/reorganize_datasets.py`](scripts/data/reorganize_datasets.py), [`convert_annotations.py`](scripts/data/convert_annotations.py), [`merge_yolo_datasets.py`](scripts/data/merge_yolo_datasets.py), [`crop_vintext.py`](scripts/data/crop_vintext.py), [`generate_synthetic_docs.py`](scripts/data/generate_synthetic_docs.py), [`integrate_p0_p2.py`](scripts/data/integrate_p0_p2.py): Tiền xử lý, hợp nhất và tích hợp dữ liệu ban đầu + P0–P2.
- [`scripts/data/annotate_documents.py`](scripts/data/annotate_documents.py): Tách thẻ ngoại/CCCD lẫn nguồn, nâng cấp outer-card GPLX/BHYT, thống nhất split.
- [`scripts/data/annotate_fields.py`](scripts/data/annotate_fields.py): Hiệu chỉnh nhãn trường thông tin (xoay BHYT, sửa `gplx_extra`, kiểm định CCCD chirality & HC).
- [`scripts/data/annotate_ocr.py`](scripts/data/annotate_ocr.py): Chuẩn hóa MRZ XML theo `ytl` và gán nhãn OCR đa động cơ GPU (`VietOCR` + `EasyOCR`).
- [`scripts/data/annotate_kie.py`](scripts/data/annotate_kie.py): Chuẩn hóa casing & sửa BIO transitions.
- [`scripts/data/annotate_corners.py`](scripts/data/annotate_corners.py) & [`scripts/data/annotate_segmentation.py`](scripts/data/annotate_segmentation.py): Sửa góc trùng `midv500`, làm sạch polygon Shapely, bổ sung `bhyt`/`gplx` seg & corners, kiểm tra perspective warp.
- [`scripts/data/refine_annotations.py`](scripts/data/refine_annotations.py): Tái tạo `shared/orientation` chỉ từ nguồn thẳng góc `0°`.
- [`scripts/data/check_cross_task_leakage.py`](scripts/data/check_cross_task_leakage.py): Băm chéo SHA-256 & 256-bit dHash phát hiện data leakage.
- [`scripts/data/check_annotation_consistency.py`](scripts/data/check_annotation_consistency.py): Kiểm tra nhất quán liên tác vụ và tổng hợp `annotation_audit.json`.
- [`scripts/data/validate_datasets.py`](scripts/data/validate_datasets.py), [`scripts/data/analyze_datasets.py`](scripts/data/analyze_datasets.py), [`scripts/data/cleanup_workspace.py`](scripts/data/cleanup_workspace.py): Kiểm định tổng thể, xuất registry CSV/JSON, dọn dẹp an toàn (`--dry-run` / `--execute`).

```bash
python scripts/data/validate_datasets.py
python scripts/data/analyze_datasets.py
python scripts/data/check_cross_task_leakage.py
python scripts/data/check_annotation_consistency.py
python scripts/data/cleanup_workspace.py
```

---

## 3. Bảng tổng hợp toàn bộ 34 Dataset chính thức

| ID | Nhóm | Tác vụ | Quy mô | Dung lượng (MB) | Định dạng | Nguồn / Giấy phép | Trạng thái | Đường dẫn |
|---|---|---|---:|---:|---|---|---|---|
| `cccd_detection` | `cccd` | Document Detection, Cls | 471 ảnh | 26.29 | YOLOv8 Det (`cccd_front`, `cccd_back`) | `phongtq/cccd-detection` v21 (`CC BY 4.0`) | `READY` | `datasets/cccd/detection` |
| `cccd_classification` | `cccd` | Document Classification | 1,700 ảnh | 153.20 | ImageFolder (`cccd_front`: 988, `cccd_back`: 712) | `phongtq` + `vietnamese-card-0vvug` + `IDVNM` (`CC BY 4.0`) | `READY` | `datasets/cccd/classification` |
| `cccd_field_detection` | `cccd` | Field & MRZ Detection | 1,677 ảnh | 151.42 | YOLOv8 Det (`15` cls incl. `cccd_title`, `mrz`) | `vietnamese-card-0vvug` + `vietnamese-card` + `IDVNM` (`CC BY 4.0`) | `READY` | `datasets/cccd/field_detection` |
| `cccd_recognition` | `cccd` | OCR Text Recognition | 1,648 crops (+`609` `needs_review`) | 10.04 | `images/{train,val,test}` + `labels/` + `gt.txt` | Multi-engine OCR QA (`CC BY 4.0`) | `READY` | `datasets/cccd/recognition` |
| `cccd_kie` | `cccd` | Key Information Extraction | 2,000 mẫu | 2.95 | JSONL BIO NER (`13` tags) | `ngocthanhdoan/vietnerm-cccd-dataset` (`MIT`) | `READY` | `datasets/cccd/kie` |
| `gplx_detection` | `gplx` | Outer-Card Detection | 336 ảnh | 17.31 | YOLOv8 Det (`gplx`) | `cccd-w1yci/vietnamese-card` (`CC BY 4.0`) | `READY` | `datasets/gplx/detection` |
| `gplx_field_detection` | `gplx` | Field Detection | 379 ảnh | 19.72 | YOLOv8 Det (`15` cls incl. `gplx_title`) | `vietnamese-card` + `gplx-detection-2jvk6` v5 (`CC BY 4.0`) | `READY` | `datasets/gplx/field_detection` |
| `gplx_segmentation` | `gplx` | Outer-Card Segmentation | 336 ảnh | 17.32 | YOLOv8 Seg (`gplx_card`) | Khung thẻ từ `gplx/detection` (`CC BY 4.0`) | `PARTIAL` | `datasets/gplx/segmentation` |
| `gplx_corner_detection` | `gplx` | 4-Corner Keypoints | 336 ảnh | 17.34 | YOLOv8 Pose (`kpt_shape: [4, 3]`) | 4 góc khung thẻ `gplx/detection` (`CC BY 4.0`) | `PARTIAL` | `datasets/gplx/corner_detection` |
| `gplx_recognition` | `gplx` | OCR Text Recognition | 1,598 crops (+`655` `needs_review`) | 6.72 | `images/{train,val,test}` + `labels/` + `gt.txt` | Multi-engine OCR QA (`CC BY 4.0`) | `READY` | `datasets/gplx/recognition` |
| `gplx_kie` | `gplx` | Key Information Extraction | 2,000 mẫu | 2.64 | JSONL BIO NER (`12` tags chuẩn) | `ngocthanhdoan/vietnerm-gplx-dataset` (`MIT`) | `READY` | `datasets/gplx/kie` |
| `bhyt_detection` | `bhyt` | Outer-Card Detection | 546 ảnh | 31.64 | YOLOv8 Det (`bhyt`) | `bhyt_dataset` v1 + `vietnamese-card` (`CC BY 4.0`) | `READY` | `datasets/bhyt/detection` |
| `bhyt_field_detection` | `bhyt` | Field Detection | 546 ảnh | 31.80 | YOLOv8 Det (`9` cls, xoay đồng bộ) | `bhyt_dataset` v1 + `vietnamese-card` (`CC BY 4.0`) | `READY` | `datasets/bhyt/field_detection` |
| `bhyt_segmentation` | `bhyt` | Outer-Card Segmentation | 546 ảnh | 31.65 | YOLOv8 Seg (`bhyt_card`) | Khung thẻ từ `bhyt/detection` (`CC BY 4.0`) | `PARTIAL` | `datasets/bhyt/segmentation` |
| `bhyt_corner_detection` | `bhyt` | 4-Corner Keypoints | 546 ảnh | 31.68 | YOLOv8 Pose (`kpt_shape: [4, 3]`) | 4 góc khung thẻ `bhyt/detection` (`CC BY 4.0`) | `PARTIAL` | `datasets/bhyt/corner_detection` |
| `bhyt_recognition` | `bhyt` | OCR Text Recognition | 1,891 crops (+`365` `needs_review`) | 8.51 | `images/{train,val,test}` + `labels/` + `gt.txt` | Multi-engine OCR QA (`CC BY 4.0`) | `READY` | `datasets/bhyt/recognition` |
| `bhyt_kie` | `bhyt` | KIE (Synthetic) | 2,000 mẫu | 2.81 | JSONL BIO NER (`16` tags, `is_synthetic: true`) | PII hư cấu tự sinh (`MIT`) | `PARTIAL` | `datasets/bhyt/kie` |
| `hc_detection` | `hc` | Passport Page Detection | 157 ảnh | 19.52 | YOLOv8 Det (`passport_info_page`) | `UniqueData` + `trainid` + `phiphi-20ww6` (`CC BY 4.0 / BY-NC-ND`) | `READY` | `datasets/hc/detection` |
| `hc_classification` | `hc` | Passport Origin (`VN` vs `Intl`) | 481 ảnh | 204.41 | ImageFolder (`vn_passport`: 164, `intl`: 317) | `khoaliamle`, `UniqueData`, `trainid`, `phiphi`, `sizhkhy`, `us_syn` | `READY` | `datasets/hc/classification` |
| `hc_field_detection` | `hc` | Passport Fields & MRZ | 276 ảnh | 83.66 | YOLOv8 Det (`10` cls) + JSONL | `khoaliamle` (144 VN syn) + `phiphi`/`mrz_det` (132 passport MRZ) | `PARTIAL` | `datasets/hc/field_detection` |
| `hc_segmentation` | `hc` | Passport Segmentation | 22 ảnh | 15.50 | YOLOv8 Seg (`passport_info_page`) | `UniqueData/generated-passports-segmentation` (`CC BY-NC-ND`) | `PARTIAL` | `datasets/hc/segmentation` |
| `hc_corner_detection` | `hc` | Passport 4-Corner Pose | 22 ảnh | 15.50 | YOLOv8 Pose (`kpt_shape: [4, 3]`) | `UniqueData/generated-passports-segmentation` (`CC BY-NC-ND`) | `PARTIAL` | `datasets/hc/corner_detection` |
| `hc_recognition` | `hc` | Passport OCR & MRZ | 2,654 dòng GT | 11.69 | Crops + `gt.txt` (`80` MRZ) / `vietnamese_gt` (`1,281`) / `international_gt` (`1,293`) | `UniqueData` + `khoaliamle` + `sizhkhy` | `READY` | `datasets/hc/recognition` |
| `hc_kie` | `hc` | Passport BIO NER | 713 mẫu | 0.57 | JSONL BIO NER (tách riêng VN & `international/`) | VN Syn (`444`) + `sizhkhy` (`109`) + `us_syn` (`160`) (`MIT/Apache-2.0`) | `READY` | `datasets/hc/kie` |
| `vintext` | `shared` | Vietnamese Scene Text | 2,000 ảnh / 42,868 crops | 1,164.69 | ICDAR/PaddleOCR + word crops | `VinAIResearch/dict-guided` (`AGPL-3.0`) | `READY` | `datasets/shared/vintext` |
| `midv500_segmentation` | `shared` | Foreign ID Segmentation | 297 ảnh | 121.29 | YOLOv8 Seg (`idcard`) | MIDV-500 HF Parquet subset (`MIT`) | `READY` | `datasets/shared/midv500/segmentation` |
| `midv500_corner_detection` | `shared` | Foreign ID 4-Corner Pose | 282 ảnh | 115.19 | YOLOv8 Pose (`kpt_shape: [4, 3]`) | MIDV-500 HF Parquet subset (`MIT`) | `READY` | `datasets/shared/midv500/corner_detection` |
| `shared_foreign_id_seg` | `shared` | Taiwan ROC ID Segmentation Ref | 108 ảnh | 5.90 | YOLOv8 Seg (`taiwan_id_front`, `taiwan_id_back`) | `idcard-vuoth/id_card_segment` v2 (`CC BY 4.0`) | `READY` | `datasets/shared/foreign_id_seg` |
| `shared_corner_detection` | `shared` | Card & Doc 4-Corner Benchmark | 976 ảnh | 267.50 | YOLOv8 Pose (`document_or_card`) | `card-corner-keypoint` + `DocCornerDataset` (`test-0`) | `READY` | `datasets/shared/corner_detection` |
| `shared_orientation` | `shared` | Orientation (`0/90/180/270`) | 3,512 ảnh | 230.04 | ImageFolder (`2,504 / 520 / 488`) | 878 nguồn thẳng góc `0°` x 4 góc xoay (`CC BY 4.0 / MIT`) | `READY` | `datasets/shared/orientation` |
| `synthetic_mockups_detection` | `shared` | Watermarked Mockups (Det/Seg/Pose) | 240 ảnh | 55.69 | YOLOv8 Det (`9` cls) / Seg / Pose | `generate_synthetic_docs.py` (`MIT`, `SYNTHETIC`) | `PARTIAL` | `datasets/shared/synthetic_mockups` |
| `synthetic_mockups_kie` | `shared` | Synthetic CanCuoc & CMND NER | 600 mẫu | 0.41 | JSONL BIO NER (`480/60/60`) | `generate_synthetic_docs.py` (`MIT`, `SYNTHETIC`) | `PARTIAL` | `datasets/shared/synthetic_mockups/kie` |
| `end_to_end` | `evaluation` | End-to-End Benchmark (`30 x 4`) | 120 mẫu | 27.76 | JPG + `ground_truth.jsonl` (5 stress conditions) | Độc lập (`MIT`, `SYNTHETIC`) | `READY` | `datasets/evaluation/end_to_end` |

---

## 4. Ma trận bao phủ theo Loại giấy tờ × Tác vụ

| Tác vụ \ Loại giấy tờ | CCCD (`cccd`) | GPLX (`gplx`) | BHYT (`bhyt`) | Hộ chiếu (`hc`) | Dùng chung / Đánh giá (`shared` / `evaluation`) |
|---|---|---|---|---|---|
| **Document Detection** | **471 ảnh** (`cccd_front`/`back`, 100% Real VN) | **336 ảnh** (`gplx` outer card) | **546 ảnh** (`bhyt` outer card) | **157 ảnh** (`passport_info_page`) | `synthetic_mockups`: 240 ảnh (**SYNTHETIC**) |
| **Document Classification** | **1,700 ảnh** (`front: 988`, `back: 712`) | Dùng chung qua anchor/OCR | Dùng chung qua anchor/OCR | **481 ảnh** (`vn: 164`, `intl: 317`) | `orientation`: **3,512 ảnh** (`0/90/180/270`) |
| **Document Segmentation** | Kết hợp `midv500` / `shared` | **336 ảnh** (`PARTIAL`) | **546 ảnh** (`PARTIAL`) | **22 ảnh** (`PARTIAL`) | `midv500`: **297**; `foreign_id_seg`: **108**; `syn`: **240** |
| **Corner Detection (4-kpt)** | Kết hợp `shared` + `midv500` | **336 ảnh** (`PARTIAL`) | **546 ảnh** (`PARTIAL`) | **22 ảnh** (`PARTIAL`) | `shared/corner`: **976**; `midv500`: **282** |
| **Orientation Cls (`0/90/180/270`)** | 331 nguồn x 4 | Dùng chung | 163 nguồn `0°` x 4 | 144 nguồn `hc_vn` x 4 | Tổng **3,512 ảnh** (`878 x 4`) |
| **Field & MRZ Detection** | **1,677 ảnh** (`15` cls incl. `97` `mrz`) | **379 ảnh** (`15` cls incl. `gplx_title`) | **546 ảnh** (`9` cls, xoay đồng bộ) | **276 ảnh** (`10` cls: `144` VN + `132` MRZ) | — |
| **OCR Text Recognition** | **1,648 crops** (`gt.txt`) | **1,598 crops** (`gt.txt`) | **1,891 crops** (`gt.txt`) | **2,654 GT** (`80` MRZ + `1,281` VN + `1,293` Intl) | `vintext`: **2,000 ảnh / 42,868 word crops** |
| **KIE / NER (BIO)** | **2,000 mẫu** (`vietnerm`) | **2,000 mẫu** (`12` tags) | **2,000 mẫu (`SYNTHETIC`)** | **713 mẫu** (VN + Intl) | `synthetic_mockups/kie`: **600 mẫu (`SYNTHETIC`)** |
| **End-to-End Evaluation** | **30 mẫu** | **30 mẫu** | **30 mẫu** | **30 mẫu** | Tổng **120 mẫu** (5 stress conditions, `SYNTHETIC`) |

---

## 5. Thu thập & Tích hợp dữ liệu bổ sung (P0–P2, `< 500 MB`)

Toàn bộ `11` nguồn mới được kiểm tra dung lượng & giấy phép trước khi tải, đảm bảo mỗi nguồn sau giải nén **dưới 500 MB**:

| Nguồn | Nền tảng | Nhiệm vụ / Đích | Dung lượng | Quy mô thô -> Tích hợp cuối | Giấy phép |
|---|---|---|---:|---:|---|
| `trainid/passport-detection-vvcwn` (v1, unaug) | Roboflow | `hc/detection`, `hc/classification` | 7.03 MB | 129 ảnh -> hợp nhất vào `hc/detection` | CC BY 4.0 |
| `phiphi-20ww6/passport-page-mrz-detection` (v1, unaug) | Roboflow | `hc/detection`, `hc/field_detection` (`mrz`) | 8.76 MB | 119 ảnh -> tách `passport_page` & `mrz` | CC BY 4.0 |
| `passport-exn5h/mrz-detection-29c4e-d5trv` (v1, unaug) | Roboflow | `hc/field_detection` & `cccd/field_detection` (`mrz`) | 58.32 MB | 111 ảnh (`97` TD1 `IDVNM` chuyển về `cccd`) | CC BY 4.0 |
| `phongtq/cccd-detection` (v21) | Roboflow | `cccd/detection`, `cccd/classification` | 66.42 MB | 1,254 ảnh -> `471` unique real VN CCCD | CC BY 4.0 |
| `idcard-vuoth/id_card_segment` (v2) | Roboflow | `shared/foreign_id_seg` (tách khỏi `cccd`) | 14.33 MB | 264 ảnh -> `108` unique (thẻ Đài Loan) | CC BY 4.0 |
| `gplx-0rjag/gplx-detection-2jvk6` (v5, unaug) | Roboflow | `gplx/field_detection` | 2.27 MB | 43 ảnh -> `43` unique (`address`, `issue_date`) | CC BY 4.0 |
| `colins-workspace/card-corner-keypoint` (v1, unaug) | Roboflow | `shared/corner_detection` (`kpt_shape: [4, 3]`) | 102.89 MB | 102 ảnh | CC BY 4.0 |
| `UniqueData/generated-vietnamese-passeports-dataset` | Hugging Face | `hc/classification` (`vn_passport`) | 27.41 MB | 20 ảnh hộ chiếu VN tổng hợp | CC BY-NC-ND 4.0 |
| `sizhkhy/passports` | Hugging Face | `hc/recognition` + `hc/kie` (`international/`) | 34.87 MB | 109 ảnh -> `1,293` word crops + `109` KIE | MIT |
| `arnaudstiegler/synthetic_us_passports_easy` (`test` shard) | Hugging Face | `hc/kie` (`international/`) + `hc/classification` | 288.75 MB | 160 mẫu (repo full `16.9 GB` bị bỏ qua) | Apache-2.0 |
| `mapo80/DocCornerDataset` (`test/data-00000.parquet`) | Hugging Face | `shared/corner_detection` | 178.57 MB | 1,000 dòng (`874` giữ lại sau loại trùng) | CC BY 4.0 / Research |

---

## 6. Quy trình Gán nhãn, Hiệu chỉnh & Kiểm định Đa vòng (Pass 1–4)

### 6.1. Tổng hợp thay đổi & sửa lỗi trước/sau

| Nhóm kiểm tra | Lỗi phát hiện | Đã hiệu chỉnh / xử lý | Lỗi còn lại |
|---|---|---:|---:|
| **Class Mapping / Phân loại sai nguồn** | `108` thẻ Đài Loan trong `cccd`; `97` CCCD mặt sau (`IDVNM`) trong `hc`; `3` box đổi nhầm class trong `gplx_extra` | Chuyển `108` thẻ Đài Loan sang `shared/foreign_id_seg`; chuyển `97` CCCD `IDVNM` sang `cccd/field_detection`; sửa `3` class `gplx_extra`; cập nhật `21` `data.yaml` & `class_mapping.json` | **`0`** |
| **Document Detection Bounding Box** | `336` box GPLX & `546` box BHYT chỉ là title anchor (`area < 0.15`); `383` anchor BHYT bị lệch góc `90/180/270` | Bảo toàn anchor vào `field_detection`, xoay đúng `546/546` thẻ BHYT, nâng cấp `882` box `gplx/bhyt` lên outer-card (`min_area = 0.973 / 0.922`) | **`0`** |
| **Field Detection Bounding Box** | `383` bộ nhãn BHYT chưa xoay theo ảnh; `3` nhãn sai class ở `gplx_extra`; `445` ảnh CCCD bị lật gương ở tập gốc | Đồng bộ góc xoay `546/546` BHYT; sửa `3` class `gplx_extra`; gắn cờ `445` ảnh CCCD gương trong `cccd_field_audit.json` và loại khỏi OCR/Classification | **`0` lỗi cú pháp/chồng lấn** (`0` tiny, `0` `IoU > 0.70`) |
| **Polygon Segmentation** | `108` đa giác trong `cccd/segmentation` cũ có đỉnh trùng liên tiếp (`4` self-intersection giả) | Chuyển sang `shared/foreign_id_seg` và loại bỏ toàn bộ đỉnh trùng liên tiếp qua Shapely | **`0`** (`invalid=0`, `dup_pts=0` trên `1,547` polygon) |
| **4-Corner Keypoints** | `4` mẫu `midv500_train_0189..0192` bị va chạm `argmin(x+y)` làm trùng góc `TL == BL` | Tái tạo từ đa giác `midv500/segmentation` bằng sắp xếp vòng quanh tâm | **`0`** (`2,402/2,402` quad đúng thứ tự `TL,TR,BR,BL`, `0` lỗi perspective warp) |
| **OCR Recognition & MRZ** | `24/40` cặp MRZ trong `hc/recognition` bị đảo dòng `#0/#1`; `738` crop CCCD gương/xoay dọc không hợp lệ; `1,629` crop bất đồng thuận/mờ/thiếu dấu | Cắt `80` line crops chuẩn thứ tự `ytl`; thu hồi `1` `id_`, loại `3` tên mất dấu (`DINH THIU TRANG`, `PHAN THU TRANG`, `VI THANH NAM`); cách ly toàn bộ `1,629` crop bất đồng thuận vào `needs_review/` | **`0` lỗi format/rò rỉ metadata** (`gt_lines: 5,137` + `hc: 2,654`, `missing_img=0`) |
| **KIE / BIO NER** | `422` dòng (`844` tags) `B/I-NATIONALITY` lệch hoa/thường trong `gplx/kie`; `10` chuyển tiếp `I-` sai & `20` nhãn `SPECIMEN` sai trong `sizhkhy` | Thống nhất `12` tags chuẩn `gplx/kie`; sửa `10` BIO transitions & xóa `20` nhãn watermark `SPECIMEN` | **`0`** (`7,313` mẫu, `58,889` entities, `bad_bio=0`, `mismatch=0`) |
| **Orientation Classification** | `383` ảnh BHYT đã xoay sẵn `90/180/270` từng bị đưa vào `shared/orientation` với giả định `0°` | Lọc chỉ giữ `878` ảnh nguồn thực sự thẳng góc `0°` -> tái tạo `3,512` ảnh (`0/90/180/270`) | **`0`** |

### 6.2. Phân loại chất lượng OCR đa động cơ (Pass 1–4)

| Bộ dữ liệu | Ứng viên OCR sạch | Bị lọc hình học/gương trước OCR | `accepted` | `corrected` | Đưa vào `gt.txt` chính thức | `needs_review` (cách ly) | `rejected` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cccd/recognition` | 2,257 | 738 | 1,600 | 48 | **1,648** (`936 / 356 / 356`) | 609 | 0 (+738 prefilter) |
| `gplx/recognition` | 2,257 | 2 | 1,478 | 120 | **1,598** (`944 / 320 / 334`) | 655 | 4 (+2 prefilter) |
| `bhyt/recognition` | 2,256 | 0 | 1,738 | 153 | **1,891** (`1,159 / 366 / 366`) | 365 | 0 |
| **Tổng (`cccd+gplx+bhyt`)** | **6,770** | **740** | **4,816** | **321** | **5,137** | **1,629** | **4 (+740 prefilter)** |

- **`hc/recognition`:** `2,654` dòng GT (`80` MRZ line crops + `1,281` VN fields + `1,293` intl entity words), `missing_images = 0`. Ghi chú trung thực: `80` chuỗi MRZ tổng hợp `UniqueData` có độ dài `43` ký tự do đặc thù nguồn sinh gốc.

---

## 7. Kiểm định Nhất quán Chéo Giữa Các Task

- **Document Detection ↔ Field Detection Containment:**
  - `gplx`: **336/336 (100.0%)** ảnh có toàn bộ field nằm trọn trong outer document box (`fields_outside_doc_box = 0`).
  - `bhyt`: **546/546 (100.0%)** ảnh có toàn bộ field nằm trọn trong outer document box (`fields_outside_doc_box = 0`).
- **Detection ↔ Classification ↔ Foreign IDs:**
  - `cccd/classification` (`1,700` ảnh) khớp `100%` nhãn mặt thẻ và đã loại toàn bộ `445` ảnh lật gương + `108` thẻ Đài Loan.
  - `hc/classification` (`481` ảnh) hoàn toàn tách biệt khỏi `97` thẻ CCCD `IDVNM`.
- **Field Detection ↔ OCR Recognition:** Tất cả `gt.txt` (`cccd: 1,648`, `gplx: 1,598`, `bhyt: 1,891`, `hc MRZ: 80`) đạt `bad_fmt = 0`, `missing_img = 0`, `empty_txt = 0`, `metadata_leak = 0`.
- **Segmentation ↔ Corner Detection:** `1,547/1,547` polygon Shapely hợp lệ; `2,402/2,402` quad đạt `TL,TR,BR,BL` và `cv2.getPerspectiveTransform` hợp lệ.
- **Orientation Convention:** Lưu rõ trong [`datasets/shared/orientation/metadata.json`](datasets/shared/orientation/metadata.json): `0/90/180/270` biểu thị góc xoay **theo chiều kim đồng hồ** đã áp dụng lên ảnh đọc xuôi `0°` (để xoay lại xuôi: xoay ngược chiều kim đồng hồ tương ứng).

---

## 8. Kiểm tra Data Leakage & Trùng lặp (SHA-256 + Dihedral dHash)

| Tiêu chí kiểm tra (`10,292` ảnh băm chéo) | Trước hiệu chỉnh | Sau hiệu chỉnh | Trạng thái |
|---|---:|---:|---|
| Trùng lặp `SHA-256` nội bộ | `shared/corner`: 2 | **0** trên tất cả 20 tập YOLO/ImageFolder; `1` cặp crop trùng text ngắn trong `val` của `bhyt/recognition` | **Sạch (`0` rò rỉ split)** |
| Rò rỉ chéo giữa các task và split (`cross_task_cross_split_sha_leaks`) | **113** (trong `hc_*`) | **0** | **Đã khắc phục hoàn toàn** |
| Rò rỉ giữa `train` và `evaluation/end_to_end` (`SHA-256`) | 0 | **0** | **Độc lập 100%** |
| Khoảng cách `256-bit dHash` nhỏ nhất giữa `end_to_end` và `train` | — | **16 bits** (`>>` ngưỡng trùng `<= 8`) | **Độc lập 100%** |

- **Lưu ý template dùng chung:** `hc/field_detection` báo `5` nhóm gần giống 64-bit dHash là do `144` ảnh hộ chiếu tổng hợp `vpassport_*` dùng chung một ảnh nền phôi (nhưng khác tên/số hộ chiếu và `sha256_duplicate_groups = 0`), và các cặp `mrz_det_*` có khoảng cách 256-bit dHash thực tế từ `36–50` bits.

---

## 9. Đánh giá Mức độ Sẵn sàng Huấn luyện (`TRAINING READINESS`)

Tổng cộng **33** hạng mục đánh giá sẵn sàng huấn luyện (`23 READY`, `10 PARTIAL`, `0 NOT_READY`):

- **`READY` (23):** `cccd_detection`, `cccd_classification`, `cccd_field_detection`, `cccd_recognition`, `cccd_kie`, `gplx_detection`, `gplx_field_detection`, `gplx_recognition`, `gplx_kie`, `bhyt_detection`, `bhyt_field_detection`, `bhyt_recognition`, `hc_detection`, `hc_classification`, `hc_recognition`, `hc_kie`, `vintext`, `midv500_segmentation`, `midv500_corner_detection`, `shared_foreign_id_seg`, `shared_corner_detection`, `shared_orientation`, `end_to_end`.
- **`PARTIAL` (10):**
  - `gplx_segmentation`, `gplx_corner_detection`, `bhyt_segmentation`, `bhyt_corner_detection`: khung thẻ cắt sát `[0,0,1,1]`, nên kết hợp `shared/corner_detection` & `midv500` cho nền tự nhiên.
  - `bhyt_kie`: `SYNTHETIC` với PII hư cấu (không có BHYT KIE thật công khai).
  - `hc_field_detection`: trường VN ngoài MRZ chủ yếu từ bộ tổng hợp `vpassport_*` chung phôi.
  - `hc_segmentation`, `hc_corner_detection`: quy mô mẫu nhỏ (`22` ảnh).
  - `synthetic_mockups_detection`, `synthetic_mockups_kie`: dữ liệu `SYNTHETIC` hỗ trợ/pretrain có watermark.
- **`NOT_READY`: `0`**.

---

## 10. Dataset bị từ chối / Khoảng trống còn tồn tại

| Repository / Nguồn | Nền tảng | Dung lượng | Lý do từ chối / bỏ qua |
|---|---|---:|---|
| `hr16/Raw-Vietnamese-ID` | Hugging Face | ~2,153 MB | Vượt `< 500 MB`, không có license |
| `hieupth/cccd`, `leeoxiang/ccc-data` | Hugging Face | 13,017 / 11,233 MB | Gated / vượt `< 500 MB` / rủi ro PII thật |
| `daominhwysi/vietnamese-ocr`, `lansinuote/ocr_id_card*` | Hugging Face | 7,350 / 3,794 / 514 MB | Đều vượt giới hạn `< 500 MB` |
| `cloverx-id/indonesian-id-card-dummy` | Hugging Face | ~33,369 MB | Vượt `< 500 MB` và sai quốc gia |
| `LeadBHYT/bhyt-legal-docs` | Hugging Face | ~330 MB | Tài liệu luật pháp quy, không phải KIE thẻ BHYT |
| `vinhnguyenxyz/CCCD-raw-images`, `anhntl131/CCCD`, `Huyendam/cccd` | Hugging Face | Chưa gán nhãn | Không license, thiếu nhãn, rủi ro PII thật |
| `arnaudstiegler/synthetic_us_passports_easy` / `mapo80/DocCornerDataset` (full repo) | Hugging Face | 16.9 GB / 10.5 GB | Quá giới hạn -> chỉ tải 1 shard `test` mỗi repo (`288.75 MB` & `178.57 MB`) |

**Khoảng trống thực tế còn lại:** (1) Chưa có tập KIE thẻ BHYT thật công khai (`bhyt/kie` là tổng hợp); (2) Hộ chiếu VN thật ngoài tự nhiên ít do bảo mật PII; (3) `1,629` crop OCR trong `needs_review/` cần con người kiểm duyệt thủ công nếu muốn thu hồi thêm.

---

## 11. Nhật ký Dọn dẹp & Lịch sử các đợt xử lý

- **Đợt 1 (Tổ chức ban đầu & VinText cleanup):** Gom dữ liệu từ `New folder/` và `datasets/raw/`, xóa `New folder/vintext/vietnamese_original.zip` (`999.02 MB` sau khi khớp 4.002/4.002 CRC32) giải phóng `999.53 MB`.
- **Đợt 2 (Tích hợp P0–P2 `< 500 MB`):** Tải 7 nguồn Roboflow + 4 nguồn/shard HF, xóa sạch `datasets/_staging` và `__pycache__`, nén chuẩn hóa `shared/orientation` từ `903.89 MB` xuống `<= 230 MB`.
- **Đợt 3 (Data Annotation, Refinement & QA):** Thực thi 12 script kiểm định/tinh chỉnh, sửa toàn bộ lỗi phát hiện ở trên, chạy `cleanup_workspace.py --execute` (`0` rác tồn dư, `DRY RUN: {"count": 0, "freed_mb": 0.0}`), và hợp nhất toàn bộ tài liệu Markdown dự án vào tệp [`README.md`](README.md) duy nhất này.

---

## 12. Phase 4 – Training Preparation & Model Baseline

Giai đoạn chuẩn bị huấn luyện (`Training Preparation`) chuyển toàn bộ dữ liệu đã kiểm định sang cấu trúc [`training_data/`](training_data/) qua **63,176 OS hardlinks** (`0` bản sao ảnh dư thừa; chỉ phát sinh **`132.88 MB`** metadata/nhãn/manifest mới, giữ trống `18.94 GB` đĩa), chuẩn hóa schema liên giấy tờ, khóa rò rỉ chéo ở cấp độ tài liệu/template, thiết lập chính sách augmentation riêng theo từng tác vụ và chạy smoke test toàn bộ 6 mô hình baseline trên GPU CUDA.

### 12.1. Môi trường phần cứng & Thư viện

- **OS / Python:** Windows 11 (`10.0.26200`), Python `3.12.10`
- **CPU / RAM / Disk:** `16` CPU cores, `23.71 GB` RAM
- **GPU / CUDA:** `NVIDIA GeForce RTX 3050 Laptop GPU` (**4.00 GB VRAM**, Compute Capability `8.6`), PyTorch `2.13.0+cu126`, CUDA `12.6`
- **Thư viện chính:** `ultralytics 8.4.215`, `transformers 5.17.0`, `datasets 5.0.1`, `accelerate 1.15.0`, `torchvision 0.28.0+cu126`, `timm 1.0.31`, `vietocr`, `easyocr`, `cv2`, `shapely`.
- **Thư viện không cài đặt (`imgaug`, `seqeval`, `jiwer`, `albumentations`):** `vietocr.model.trainer.Trainer` lỗi do thiếu `imgaug` trên Python 3.12 -> đã viết [`scripts/training/train_vietocr.py`](scripts/training/train_vietocr.py) thuần PyTorch trực tiếp dùng `vietocr.tool.translate.build_model` (không tạo LMDB, không cần `imgaug`), và tự cài đặt bộ tính `CER`, `WER`, `Exact Match`, `PCK`, `BIO NER Precision/Recall/F1` trong [`scripts/training/metrics.py`](scripts/training/metrics.py).

### 12.2. Kết quả Kiểm định Tiền Huấn luyện (`Targeted Pre-training Audit`)

Báo cáo đầy đủ tại [`training_data/metadata/pretraining_audit_report.json`](training_data/metadata/pretraining_audit_report.json) cùng 5 ảnh kiểm tra trực quan trong `training_data/metadata/audit_previews/`:

1. **Kiểm tra trực quan Bounding Box GPLX / BHYT:** Xác nhận trực quan trên `gplx_bhyt_boxes.png` và số liệu `gplx/detection` (`336/336`, `area_med=0.992`), `bhyt/detection` (`546/546`, `area_med=0.972`) ôm sát mép thẻ vật lý (lưu ý ảnh nguồn vốn đã crop chặt khung thẻ); `gplx/field_detection` (`379` ảnh, `4,675` boxes) và `bhyt/field_detection` (`546` ảnh, `4,914` boxes) khớp sát chữ kể cả các góc xoay `0/90/180/270`.
2. **Phân biệt Corner GT thực tế vs Suy diễn từ khung hộp:**
   - **GT phối cảnh thực/tổng hợp (`1,280` đưa vào `training_data/corner_detection`):** `shared/corner_detection` (`976`: `969` nghiêng tự nhiên + `7` thẳng), `midv500/corner_detection` (`282/282` nghiêng tự nhiên), `hc/corner_detection` (`22` tổng hợp).
   - **Suy diễn từ bbox cắt sát (`882` đã loại khỏi `corner_detection`):** `gplx/corner_detection` (`336/336` `axis_aligned_rect`) và `bhyt/corner_detection` (`546/546` `axis_aligned_rect`), cùng `240` `synthetic_mockups` có watermark.
3. **445 ảnh CCCD lật gương:** Toàn bộ `445` ảnh (`mirrored_90: 132`, `mirrored_180: 146`, `mirrored_270: 167`) chỉ nằm ở `train` của `cccd/field_detection`, `0` ảnh lọt vào `cccd/detection` hay `cccd/classification`. Kiểm tra trực quan (`cccd_mirrored_vs_upright.png`) xác nhận chữ bị đảo ngược gương trái-phải -> **đã loại khỏi `training_data/field_detection`** (`excluded_samples.jsonl`) để giữ nguyên hardlink mà không học prior chữ lật ngược.
4. **MRZ không đúng độ dài chuẩn:** `80/80` dòng MRZ trong `hc/recognition/gt.txt` (`UniqueData`) có độ dài **`43` ký tự** (thay vì `44` ký tự theo chuẩn ICAO 9303 TD3), charset `[A-Z0-9<]` hợp lệ (`0` ký tự lạ), nhưng không thể áp dụng check-digit offset 44 ký tự chuẩn.
5. **Nguồn gốc OCR & Phát hiện lỗi `khoaliamle`:**
   - `cccd` (`1,648`), `gplx` (`1,598`), `bhyt` (`1,891`) được gắn cờ nguồn `pseudo_label_multi_engine_ocr` (đồng thuận `VietOCR + EasyOCR`, **chưa có chuyên gia người duyệt toàn bộ**).
   - `vintext` (`42,868`) là `human_annotated_icdar`; `hc_recognition_intl` (`1,293`) là `dataset_ground_truth`.
   - Phát hiện `khoaliamle/Synthetic-Passport-Dataset` (`hc/recognition/vietnamese_fields`, `1,281` crops & `hc/kie/vn_passport_fields_extra.jsonl`, `144` mẫu) chứa `571` chuỗi dấu tiếng Việt ngẫu nhiên vô nghĩa (`ỈÊÒGỎỔẮPỀUẬÁ`) và bị lệch vùng crop so với nhãn (`dob` gán nhầm lên ảnh `Nữ/F`) -> **đã loại khỏi `training_data/text_recognition` & `training_data/kie`**.
6. **Cách ly tuyệt đối `needs_review/`:** Đã kiểm chứng `1,629` file trong `needs_review/` (`cccd: 609`, `gplx: 655`, `bhyt: 365`) có **`0` trùng lặp** với tập nhãn chính thức `training_data/text_recognition`.
7. **Kiểm tra Giấy phép & Quyền sử dụng:** Cờ giới hạn thương mại đối với `vintext` (**`AGPL-3.0`** — yêu cầu mở mã nguồn khi phân phối dịch vụ mạng), `UniqueData` (`hc_detection/cls/seg/corner/recognition` — **`CC BY-NC-ND 4.0`**, phi thương mại/không phái sinh), và `DocCornerDataset` trong `shared_corner_detection` (**`Research use only`**). Vì vậy `text_recognition` tách sẵn bộ `vn_id_real_*` (`5,137` mẫu `CC BY 4.0`, không gồm `vintext`) và `id_card_*` (`6,510`) bên cạnh `all_*` (`49,378`).

### 12.3. Thống kê `training_data/` & Global Split Manifest

Khởi tạo bởi [`scripts/training/build_global_splits.py`](scripts/training/build_global_splits.py) và [`scripts/training/prepare_training_data.py`](scripts/training/prepare_training_data.py) bằng **Union-Find** theo `sha256`, `parent_image_id`, `source_document_id`, `template_id` (`tpl:khoaliamle_vn_passport` gom toàn bộ `144` hộ chiếu phôi chung về `train`), và `video_id`:
- **Tổng bản ghi kiểm kê:** `75,206` bản ghi thuộc `14,864` nhóm liên kết.
- **Rò rỉ split chéo nhóm (`cross_split_group_leaks_after_resolution`):** **`0`**.
- **Trùng lặp với `datasets/evaluation/end_to_end` (`120` mẫu):** **`0` (`SHA-256`)**, tập `end_to_end` hoàn toàn đứng ngoài `training_data/`.

| Nhóm trong `training_data/` | Định dạng & Số lớp | Train | Val | Test | Real / Synthetic | Đã loại (`excluded`) | Đường dẫn |
|---|---|---:|---:|---:|---|---:|---|
| `document_detection` | YOLOv8 Det (`5`: `cccd_front`, `cccd_back`, `gplx`, `bhyt`, `passport_info_page`) | 1,212 | 148 | 150 | 1,497 / 13 | 240 (`syn_mockups`) | [`training_data/document_detection`](training_data/document_detection) |
| `document_classification` | ImageFolder (`6`: `cccd_front/back`, `gplx`, `bhyt`, `vn/intl_passport`) | 2,602 | 232 | 229 | 2,899 / 164 | 0 | `training_data/document_classification` |
| `corner_detection` | YOLOv8-pose (`1` cls, `4` kpts `[TL,TR,BR,BL]`) | 1,028 | 153 | 99 | 1,258 / 22 | 1,122 (`882` bbox-derived + `240` syn) | [`training_data/corner_detection`](training_data/corner_detection) |
| `orientation` | ImageFolder (`4`: `0`, `90`, `180`, `270` CW) | 2,620 | 464 | 428 | 1,976 / 1,536 | 0 | `training_data/orientation` |
| `field_detection` | YOLOv8 Det (`27` canonical classes đa giấy tờ) | 2,090 | 171 | 172 | 2,289 / 144 | 445 (`cccd` lật gương) | [`training_data/field_detection`](training_data/field_detection) |
| `text_detection` | Hardlinked images + `{train,val,test}_det.jsonl` (`VinText`, `AGPL-3.0`) | 1,200 | 300 | 500 | 2,000 / 0 | 0 | [`training_data/text_detection`](training_data/text_detection) |
| `text_recognition` (`all` / `vn_id_real`) | GT UTF-8 + hardlinked crops (`vn_id_real`: `5,137` crops) | 29,947 | 8,331 | 11,100 | 49,298 / 80 | 2,910 (`1,629` `needs_review` + `1,281` `khoaliamle`) | [`training_data/text_recognition`](training_data/text_recognition) |
| `kie` (`all` / `real_only`) | BIO NER JSONL (`31` tags / `15` canonical entities) | 5,054 | 616 | 630 | 4,000 / 2,300 | 1,013 (`144` gibberish + `269` intl + `600` syn) | [`training_data/kie`](training_data/kie) |

#### Chi tiết Phân bố Class & Thực thể trong `training_data/`

- **`document_detection` (`1,517` boxes / `1,510` ảnh):** `bhyt: 546`, `cccd_back: 413`, `gplx: 336`, `passport_info_page: 158`, `cccd_front: 64`.
- **`document_classification` (`3,063` ảnh):** `cccd_front: 988`, `cccd_back: 712`, `bhyt: 546`, `gplx: 336`, `intl_passport: 317`, `vn_passport: 164`.
- **`corner_detection` (`1,280` ảnh GT phối cảnh/hộ chiếu):** `shared_cor` + `midv500_cor` (`real_perspective_gt: 1,258`), `hc_cor` (`synthetic_dataset_ground_truth: 22`).
- **`orientation` (`3,512` ảnh):** Cân bằng tuyệt đối `0°: 878`, `90°: 878`, `180°: 878`, `270°: 878`.
- **`field_detection` (`27` lớp, `2,433` ảnh sạch sau loại `445` CCCD gương):** `id: 2,132`, `name: 1,995`, `dob: 1,995`, `expire_date: 1,851`, `gender: 1,619`, `nationality: 1,446`, `origin_place2: 1,245`, `cccd_title: 929`, `current_place2: 929`, `issue_place: 925`, `current_place1: 892`, `issue_date: 795`, `bhyt_title: 546`, `initial_hospital: 546`, `license_level: 381`, `gplx_title: 336`, `issue_day: 336`, `issue_month: 336`, `issue_year: 336`, `origin_place1: 273`, `mrz: 230`, `id_back: 206`, `personal_identifi: 206`, `cmnd: 144`, `nameid: 144`, `pob: 144`, `address: 64`.
- **`text_detection` (`2,000` ảnh VinText):** `43,100` polygon đọc được + `12,984` polygon mask `###` (`ignore=true`).
- **`text_recognition` (`49,378` crops sạch):** `vintext_rec: 42,868`, `bhyt_rec: 1,891`, `cccd_rec: 1,648`, `gplx_rec: 1,598`, `hc_rec_intl: 1,293`, `hc_rec_mrz: 80` *(subset `vn_id_real`: `3,039 / 1,042 / 1,056` = `5,137`; subset `id_card`: `6,510`)*.
- **`kie` (`6,300` mẫu VN sạch; `real_only`: `3,214 / 386 / 400` = `4,000`):** `id_number: 6,300`, `full_name: 6,300`, `date_of_birth: 6,300`, `place_of_residence: 4,853`, `nationality: 4,722`, `gender: 3,998`, `expiry_date: 3,891`, `issue_date: 3,412`, `initial_hospital: 2,000`, `valid_from: 2,000`, `five_years_date: 2,000`, `license_class: 1,999`, `place_of_origin: 1,891`, `issue_place: 1,413`, `mrz: 600`.

### 12.4. Chính sách Augmentation theo Tác vụ (Chỉ áp dụng tập `train`)

| Tác vụ | Config YAML | Lật (`fliplr/flipud`) | Xoay (`degrees`) | Mosaic | Photometric / Quy tắc bảo toàn |
|---|---|---:|---:|---:|---|
| `document_detection` | [`doc_detection.yaml`](configs/training/doc_detection.yaml) | `0.0 / 0.0` | `15.0` | `0.50` | Bảo toàn chiều chữ thẻ; scale `0.30`, perspective `0.0005`, HSV jitter |
| `corner_detection` | [`corner_detection.yaml`](configs/training/corner_detection.yaml) | `0.0 / 0.0` | `25.0` | **`0.0`** | Tắt Mosaic & flips để không cắt đứt/đảo tứ giác `[TL,TR,BR,BL]` |
| `orientation` | [`orientation_cls.yaml`](configs/training/orientation_cls.yaml) | **`0.0 / 0.0`** | **`0.0`** | `0.0` | Cấm tuyệt đối mọi phép xoay/lật làm sai nhãn `{0,90,180,270}` |
| `field_detection` | [`field_detection.yaml`](configs/training/field_detection.yaml) | `0.0 / 0.0` | `8.0` | `0.30` | Cấm lật để bảo toàn hướng đọc từ trái sang phải của trường thông tin |
| `text_recognition` | [`vietocr_recognition.yaml`](configs/training/vietocr_recognition.yaml) | `0.0 / 0.0` | `±2.5°` | — | `OcrTrainAugmenter`: nghiêng rất nhẹ, brightness/contrast, GaussianBlur(3x3) |
| `kie` | [`phobert_kie.yaml`](configs/training/phobert_kie.yaml) | — | — | — | Không biến đổi làm lệch span BIO |

### 12.5. Kết quả Smoke Test trên CUDA (2 epochs/mô hình, RTX 3050 4 GB VRAM)

Toàn bộ kết quả smoke test được lưu tại [`runs/baseline_evaluation_smoke.json`](runs/baseline_evaluation_smoke.json) (lưu ý: chỉ là **smoke test 2 epochs với subset nhỏ** để kiểm định DataLoader, CUDA AMP FP16, loss, validation và checkpoint — không phải hiệu năng hội tụ cuối cùng):

| Pipeline | Model / Config | Cấu hình chạy trên 4 GB VRAM | Chỉ số kiểm định thu được sau 2 epochs | Latency / mẫu | Checkpoint |
|---|---|---|---|---:|---|
| **Document Detection** | `YOLOv8n` (`3.01M` params) | `imgsz=640, batch=8, nbs=32, amp=True, fraction=0.25` | `P=0.6219`, `R=0.1818`, `F1=0.2814`, `mAP@50=0.0717`, `mAP@50:95=0.0352` | `13.465 ms` | `runs/document_detection/yolov8n_baseline_smoke/weights/best.pt` |
| **Corner Detection** | `YOLOv8n-pose` | `imgsz=640, batch=8, nbs=32, amp=True, fraction=0.25` | `Box mAP@50=0.4094`, `Pose mAP@50=0.3539`, `PCK@0.05=0.0031`, `PCK@0.10=0.0719` | `26.816 ms` | `runs/corner_detection/yolov8n_pose_baseline_smoke/weights/best.pt` |
| **Orientation Cls** | `YOLOv8n-cls` (`1.44M` params) | `imgsz=320, batch=16, amp=True, fraction=1.0` | `Top1 Acc=1.0`, `Macro P/R/F1=1.0`, `Exact Match=1.0` | `8.404 ms` | `runs/orientation/yolov8n_cls_baseline_smoke/weights/best.pt` |
| **Field Detection** | `YOLOv8s` (`11.14M` params) | `imgsz=640, batch=4, nbs=16, amp=True, fraction=0.25` | `P=0.3681`, `R=0.2306`, `F1=0.2836`, `mAP@50=0.2603`, `mAP@50:95=0.1131` | `59.738 ms` | `runs/field_detection/yolov8s_baseline_smoke/weights/best.pt` |
| **Text Recognition** | `VietOCR (vgg_transformer)` | `32x[32..512], batch=16, amp=True, 256 tr / 128 val` | `train_loss: 1.0464 -> 0.7828`, `val_loss=0.7791`, `CER=0.0379`, `WER=0.0847`, `Exact Match=0.8906` | `50.321 ms` | `runs/text_recognition/vietocr_baseline_smoke/best.pth` |
| **KIE / NER (thử nghiệm)** | `PhoBERT (vinai/phobert-base)` | `max_len=256, batch=8, grad_accum=2, fp16=True, 256 tr / 128 val` | `train_loss: 2.177 -> 1.2476`, `val_loss: 1.3839 -> 1.1566`, `pred_entities: 0 -> 6`, `F1=0.0` (mới 32 optimizer steps trên 31 BIO tags) | `14.819 ms` | `runs/kie/phobert_baseline_smoke/best_checkpoint` |

- **Kiểm tra read-only trên `evaluation/end_to_end` (`120` mẫu):** Không dùng để train/chọn checkpoint; probe read-only 30 ảnh với checkpoint smoke `YOLOv8n` đạt `detection_non_empty_rate=0.60`, latency `17.109 ms/ảnh`.

### 12.6. Cấu hình Huấn luyện Đề xuất theo Phần cứng & Hướng dẫn chạy (`RTX 3050 4.00 GB VRAM`)

Để tối ưu trên GPU **4.00 GB VRAM**, toàn bộ cấu hình trong [`configs/training/`](configs/training/) sử dụng mixed precision (`amp=True` / `fp16=True`), batch nhỏ kết hợp gradient accumulation (`nbs` / `grad_accum_steps`), và giới hạn `workers=2` cho Windows 11:

| Pipeline | Config YAML | `imgsz` / `max_len` | `batch` (`eff_batch`) | Epochs / Patience | Optimizer & LR | Ghi chú tối ưu phần cứng |
|---|---|---:|---:|---:|---|---|
| **Document Detection** | [`doc_detection.yaml`](configs/training/doc_detection.yaml) | `640` | `8` (`nbs=32`) | `80 / 20` | `AdamW, lr0=0.002` | ~1.2–1.6 GB VRAM với AMP FP16 |
| **Corner Detection** | [`corner_detection.yaml`](configs/training/corner_detection.yaml) | `640` | `8` (`nbs=32`) | `100 / 25` | `AdamW, lr0=0.002` | `pose=12.0, kobj=2.0, mosaic=0.0` |
| **Orientation Cls** | [`orientation_cls.yaml`](configs/training/orientation_cls.yaml) | `320` | `16` (`nbs=64`) | `50 / 15` | `AdamW, lr0=0.001` | ~0.44 GB VRAM đã đo khi smoke test |
| **Field Detection** | [`field_detection.yaml`](configs/training/field_detection.yaml) | `640` | `4` (`nbs=16`) | `100 / 25` | `AdamW, lr0=0.0015` | Bắt buộc `batch=4` cho `YOLOv8s` trên 4 GB VRAM |
| **Text Recognition** | [`vietocr_recognition.yaml`](configs/training/vietocr_recognition.yaml) | `32x[32..512]` | `16` (`workers=2/0`) | `30` | `AdamW, lr=3e-4` | Dùng width-bucketing + AMP FP16, không tạo LMDB |
| **KIE / NER** | [`phobert_kie.yaml`](configs/training/phobert_kie.yaml) | `max_len=256` | `8` (`grad_accum=2`) | `10` | `AdamW, lr=3e-5` | Effective batch `16`, `fp16=True`, hỗ trợ `--real-only` |

```bash
# 1. Audit tiền huấn luyện & sinh ảnh kiểm định trực quan
python -u scripts/training/audit_pretraining.py

# 2. Tạo Global Split Manifest & lắp ráp training_data/ (hardlinks)
python -u scripts/training/build_global_splits.py
python -u scripts/training/prepare_training_data.py

# 3. Smoke test (đã kiểm chứng) hoặc Full Training (bỏ --smoke khi sẵn sàng huấn luyện đầy đủ)
python -u scripts/training/train_yolo.py --config configs/training/doc_detection.yaml [--smoke]
python -u scripts/training/train_yolo.py --config configs/training/corner_detection.yaml [--smoke]
python -u scripts/training/train_yolo.py --config configs/training/orientation_cls.yaml [--smoke]
python -u scripts/training/train_yolo.py --config configs/training/field_detection.yaml [--smoke]
python -u scripts/training/train_vietocr.py --config configs/training/vietocr_recognition.yaml [--smoke]
python -u scripts/training/train_phobert_kie.py --config configs/training/phobert_kie.yaml [--smoke]

# 4. Tổng hợp báo cáo đánh giá baseline
python -u scripts/training/evaluate_baseline.py --mode smoke
```

### 12.7. Các vấn đề & Hạn chế chưa giải quyết trước Full Training

1. **Mất cân bằng lớp `cccd_front` trong `document_detection`:** Chỉ có `64` box `cccd_front` so với `413` `cccd_back` (`cccd_classification` có tới `988` `cccd_front` nhưng là ảnh crop toàn thẻ không có hộp nền tự nhiên) -> cần theo dõi per-class `mAP` cho `cccd_front` hoặc cân nhắc oversampling/focal weight khi full training.
2. **Độ tin cậy nhãn OCR (`cccd`, `gplx`, `bhyt`):** Toàn bộ `5,137` nhãn OCR chính thức trên thẻ thật VN là pseudo-label từ đồng thuận đa động cơ (`VietOCR + EasyOCR`), chưa qua người kiểm duyệt thủ công toàn bộ; `1,629` mẫu trong `needs_review/` vẫn bị cách ly.
3. **Chất lượng & Quy mô dữ liệu Hộ chiếu VN (`hc`):** Ảnh hộ chiếu ngoài tự nhiên (`hc_corner_detection`) mới có `22` mẫu tổng hợp (`CC BY-NC-ND 4.0`); trường VN ngoài MRZ chủ yếu từ 1 phôi tổng hợp `khoaliamle` (`144` ảnh, đã khóa vào `train`), đồng thời `80` dòng MRZ tổng hợp dài `43` ký tự thay vì `44`.
4. **Hội tụ KIE đa giấy tờ (`PhoBERT`):** `bhyt_kie` (`2,000`) và `hc_kie_vn` (`300`) vẫn là dữ liệu tổng hợp; trong smoke test 2 epochs (`32` optimizer steps), `PhoBERT` giảm loss tốt nhưng mới dự đoán `6` thực thể (`F1=0.0`), cần chạy đủ `10` epochs (`~3,150` steps) hoặc chế độ `--real-only` (`cccd + gplx`, `4,000` mẫu) để đo `F1` hội tụ thực tế.
5. **Giới hạn giấy phép thương mại:** Nếu triển khai thương mại đóng gói, cần loại `vintext` (`AGPL-3.0`), `UniqueData` (`CC BY-NC-ND 4.0`) và `DocCornerDataset` (`Research use only`), ưu tiên dùng bộ `vn_id_real` (`CC BY 4.0`) và nguồn `MIT/Apache-2.0/CC BY 4.0`.

---

## 13. Phase 5 — Full Model Training, Evaluation & Optimization

Phase 5 hoàn tất toàn bộ quá trình kiểm định tiền huấn luyện (Pre-training Verification), huấn luyện đầy đủ **7 mô hình** tuần tự trên GPU cục bộ, so sánh đối chứng với Pretrained / Rule-based / Smoke baselines, phân tích lỗi dự đoán và đóng gói **Model Registry** phục vụ tích hợp hệ thống ở Phase 6.

### 13.1. Môi trường Thực thi & Ràng buộc Phần cứng

- **Hệ điều hành & Runtime:** Windows 11, Python `3.12.10`, PyTorch `2.13.0+cu126`, CUDA `12.6`, Ultralytics `8.4.215`, Transformers `5.17.0`, OpenCV `5.0.0`, PIL `12.3.0`.
- **Phần cứng:** NVIDIA GeForce **RTX 3050 Laptop GPU (`4.00 GB` VRAM)**, 16 nhân CPU, RAM hệ thống `23.71 GB`, dung lượng trống cuối Phase 5: **`64.71 GB`**.
- **Chính sách chạy an toàn trên 4 GB VRAM:** Chỉ huấn luyện **1 mô hình tại một thời điểm**, bật `amp=True` / `fp16=True`, giới hạn `workers` (`0–2`), dùng gradient accumulation (`nbs` / `grad_accum_steps`) và cơ chế tự giảm `batch_size` khi OOM + resume checkpoint cho toàn bộ pipeline. Toàn bộ 7 mô hình đạt `nan_inf_detected = false`.

### 13.2. Kiểm định Tiền Huấn luyện & Đóng băng Dataset (`phase5_freeze_v1`)

Toàn bộ bước kiểm định được ghi nhận tại [`training_data/metadata/phase5_pretraining_verification.json`](training_data/metadata/phase5_pretraining_verification.json) và đóng băng SHA-256 tại [`training_data/metadata/dataset_freeze_v1.json`](training_data/metadata/dataset_freeze_v1.json):

1. **Document Detection (Khắc phục mất cân bằng `cccd_front`):**
   - Ghép **`+260`** thẻ `cccd_front` từ `training_data/document_classification/train` lên nền tự nhiên đa tỷ lệ/phối cảnh kèm bbox chính xác và bổ sung **`100`** ảnh nền âm tính (`0` thẻ) từ `vintext/train` vào riêng tập `train`.
   - Tập `train` tăng lên **`1,572`** ảnh (`cccd_front` tăng từ `54 -> 314` box; `bhyt: 436`, `cccd_back: 332`, `gplx: 268`, `passport_info_page: 129`, `negatives: 100`), giữ nguyên **`val = 148`** và **`test = 150`**.
2. **Corner Detection (Xác minh PCK & Phối cảnh):**
   - Chuẩn hóa hàm `compute_pck` trong [`scripts/training/metrics.py`](scripts/training/metrics.py) tính khoảng cách L2 chuẩn hóa theo **đường chéo bbox** (`PCK@0.05`, `PCK@0.10`, `mean_norm_err`), ghép instance theo best IoU trong [`scripts/training/train_yolo.py`](scripts/training/train_yolo.py), kiểm tra thứ tự `[TL, TR, BR, BL]` (`order_valid_rate`), kiểm tra `cv2.getPerspectiveTransform` (`perspective_warp_valid_rate`) và xuất ảnh trực quan `runs/corner_detection/yolov8n_pose_baseline/val_corners_preview.png`.
3. **Orientation Classification (Chẩn đoán shortcut 100% & Stress Val):**
   - Kiểm tra dữ liệu xác nhận `0°/180°` đều là thẻ ngang (`878/878` có `W > H`), còn `90°/270°` gồm `403` portrait (`H > W`) và `475` landscape kèm vị trí dải màu/header cố định nên `YOLOv8n-cls` dễ đạt `100%` trên ảnh crop sạch.
   - Đã tạo thêm tập **`val_stress`** (`464` ảnh từ `val` đặt lên khung vuông `384x384` nền họa tiết với nghiêng `±8°`, nhiễu/chiếu sáng) để đo độ bền thực tế.
4. **Field Detection (Làm sạch nhãn OCR tổng hợp `vpassport_*` & Remap `24` lớp):**
   - Kiểm tra bằng `VietOCR` trên `15` ảnh `khoaliamle` (`vpassport_*` trong `train`) phát hiện **`15/15` lỗi `dob`** (đọc ra `"Nam/M"`, `"Nữ"`) và **`15/15` lỗi `gender`** (đọc ra `"Adjudiàứng"`, `"036000000000"`).
   - Đã loại bỏ toàn bộ **`144`** mẫu `hc_fld_*vpassport_*` khỏi `training_data/field_detection/train` và bỏ 3 lớp chỉ tồn tại trong bộ này (`pob`, `cmnd`, `nameid`, đều có `0` instance ở `val`/`test`). Tập `field_detection` chính thức khóa ở **`24` lớp**, **`1,946` train / `171` val / `172` test**.
5. **Text Recognition (Cô lập MRZ tổng hợp `43` ký tự):**
   - Tách riêng **`80`** dòng MRZ tổng hợp `43` ký tự vào `mrz_synthetic_43char_{train,val,test}_gt.txt` (`64 / 8 / 8`), giữ tập sạch `id_card` (`4,221 / 1,153 / 1,056`) và `all` (`29,883 / 8,323 / 11,092`).
6. **Dataset Freeze & Tập Đánh giá Độc lập:**
   - Giữ nguyên [`datasets/evaluation/end_to_end`](datasets/evaluation/end_to_end) (`120` mẫu, SHA-256 `e2e_ground_truth` không đổi) ở chế độ khóa hoàn toàn trong suốt Phase 5 để dành riêng cho đánh giá Phase 6.

### 13.3. Bảng So sánh Tổng hợp Toàn bộ 7 Mô hình (Smoke vs Pretrained/Rule vs Full Training)

Số liệu trích xuất trực tiếp từ [`runs/model_comparison.csv`](runs/model_comparison.csv) và [`runs/full_training_summary.json`](runs/full_training_summary.json):

| # | Tác vụ | Giai đoạn / Thử nghiệm | Kiến trúc | Metric chính | Val Score | Test Score | Latency / mẫu | Peak VRAM | Model Size |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | **Document Detection** | Smoke (2 ep) | `YOLOv8n` | `mAP@50` | `0.0717` | `-` | `13.465 ms` | `-` | `-` |
| 1 | **Document Detection** | **Full Train (80 ep, best 71)** | `YOLOv8n` | `mAP@50` (`mAP@50-95`) | **`0.9950`** (`0.9754`) | **`0.9713`** (`0.9511`) | `16.706 ms` | `989.08 MB` | `6.20 MB` |
| 2 | **Document Classification** | **Full Train (best 17/50)** | `YOLOv8n-cls` | `Top1 Acc` (`Macro F1`) | **`1.0000`** (`1.0000`) | **`0.9956`** (`0.9959`) | `19.369 ms` | `377.13 MB` | `2.84 MB` |
| 3 | **Corner Detection** | Smoke (2 ep) | `YOLOv8n-pose` | `Pose mAP@50` | `0.3539` | `-` | `26.816 ms` | `-` | `-` |
| 3 | **Corner Detection** | **Full Train (100 ep, best 99)** | `YOLOv8n-pose` | `Pose mAP@50` (`PCK@0.10`) | **`0.9937`** (`0.9412`) | **`0.9939`** (`0.9141`) | `143.714 ms` | `987.82 MB` | `6.10 MB` |
| 4 | **Orientation Cls** | Smoke (2 ep) | `YOLOv8n-cls` | `Top1 Acc` | `1.0000` | `-` | `8.404 ms` | `-` | `-` |
| 4 | **Orientation Cls** | **Full Train (best 12/50)** | `YOLOv8n-cls` | `Top1 Acc` (`val_stress`) | **`1.0000`** (`0.9547`) | **`1.0000`** | `12.224 ms` | `414.58 MB` | `2.83 MB` |
| 5 | **Field Detection** | Smoke (2 ep) | `YOLOv8s` | `mAP@50` | `0.2603` | `-` | `59.738 ms` | `-` | `-` |
| 5 | **Field Detection** | **Full Train (100 ep, best 87)** | `YOLOv8s` | `mAP@50` (`mAP@50-95`) | **`0.9877`** (`0.7815`) | **`0.9843`** (`0.7695`) | `150.078 ms` | `1,824.19 MB` | `21.48 MB` |
| 6 | **Text Recognition** | `pretrained` baseline | `VietOCR (vgg_transformer)` | `CER` (thấp hơn tốt hơn) | `0.0493` | **`0.0034`** *(id_card)* | `25.200 ms` | `0 MB` | `-` |
| 6 | **Text Recognition** | `mixed_non_pseudo` (best 5/15) | `VietOCR (vgg_transformer)` | `CER` | `0.0395` | `0.0194` *(id_card)* | `53.478 ms` | `1,015.15 MB` | `144.76 MB` |
| 6 | **Text Recognition** | **`domain_vn_id` (best 15/20)** | `VietOCR (vgg_transformer)` | `CER` (`Char Acc`) | **`0.0285`** (`0.9715`) | `0.0052` (`0.9948`) | `37.149 ms` | `1,194.69 MB` | `144.76 MB` |
| 7 | **KIE / NER** | `rule_regex_baseline` | `Rule + Regex` | `Entity F1` | `0.4587` | `0.4564` | `0.467 ms` | `0 MB` | `0 MB` |
| 7 | **KIE / NER** | `real_only` (10 ep, best 10) | `PhoBERT` | `Entity F1` (`EM`) | `0.9986` (`0.9845`) | `0.9989` (`0.9875`) | `22.819 ms` | `2,956.88 MB` | `514.78 MB` |
| 7 | **KIE / NER** | **`real_plus_synthetic` (best ep 6/10)** | `PhoBERT` | `Entity F1` (`EM`) | **`0.9996`** (`0.9935`) | **`0.9992`** (`0.9905`) | `18.989 ms` | `2,963.06 MB` | `514.78 MB` |

*(Ghi chú thời gian huấn luyện và cấu hình thực tế: `Document Detection` hoàn tất epoch 69–80 sau resume trong `459.66s`, tổng kèm 68 epoch đầu `~3,830.30s`; `Document Classification` `665.77s`; `Corner Detection` `4,758.56s`; `Orientation` `486.46s`; `Field Detection` đã chuyển tối ưu `batch=8` và `resume` từ epoch 66 với phần cuối `2,207.57s`; `VietOCR domain_vn_id` fine-tune với `lr=5.0e-5` trong `3,395.53s`; `PhoBERT real_plus_synthetic` chọn checkpoint tốt nhất từ epoch 6/10 và hoàn tất 3 epoch cuối sau resume trong `462.96s`.)*

### 13.4. Chi tiết Kết quả Đánh giá Từng Mô hình

1. **Model 01 — Document Detection (`YOLOv8n`, 5 lớp):**
   - **Val (`148` ảnh):** `P=0.9960, R=1.0000, F1=0.9980, mAP@50=0.9950, mAP@50-95=0.9754`, latency `13.236 ms`. Tất cả 5 lớp (`cccd_front`, `cccd_back`, `gplx`, `bhyt`, `passport_info_page`) đều đạt `AP50=0.9950`.
   - **Test (`150` ảnh):** `P=0.9759, R=0.9844, F1=0.9801, mAP@50=0.9713, mAP@50-95=0.9511`. Trong đó `cccd_front` đạt `AP50=0.9950 / AP50-95=0.9950` (cải thiện triệt để vấn đề thiếu mẫu ở Phase 4); `cccd_back`, `gplx`, `bhyt` đạt `AP50=0.9950`; riêng `passport_info_page` đạt `AP50=0.8766` (`P=0.9355, R=0.9375`).
2. **Model 02 — Document Classification (`YOLOv8n-cls`, 6 lớp):**
   - **Val (`232` ảnh):** `Accuracy = 1.0000, Macro P/R/F1 = 1.0000`, latency `16.346 ms`.
   - **Test (`229` ảnh):** `Accuracy = 0.9956, Precision Macro = 0.9946, Recall Macro = 0.9972, F1 Macro = 0.9959`. `5/6` lớp đạt `F1=1.0` (`bhyt: 55`, `cccd_front: 48`, `gplx: 34`, `vn_passport: 2`), `cccd_back` đạt `F1=0.9916` (`59/60`), `intl_passport` đạt `F1=0.9836` (`30/30` recall).
3. **Model 03 — Corner Detection (`YOLOv8n-pose`, 4 keypoints `[TL, TR, BR, BL]`):**
   - **Val (`153` ảnh):** `Box mAP@50=0.9729`, `Pose mAP@50=0.9937`, `Pose mAP@50-95=0.9679`, `PCK@0.05=0.8333`, `PCK@0.10=0.9412`, `mean_norm_err=0.0500`, `order_valid_rate=0.9869`, `perspective_warp_valid_rate=0.9869`.
   - **Test (`99` ảnh):** `Box mAP@50=0.9755`, `Pose mAP@50=0.9939`, `Pose mAP@50-95=0.9647`, `PCK@0.05=0.7551`, `PCK@0.10=0.9141`, `mean_norm_err=0.0527`, `order_valid_rate=0.9899`, `perspective_warp_valid_rate=0.9899`.
4. **Model 04 — Orientation Classification (`YOLOv8n-cls`, `{0, 90, 180, 270}`):**
   - **Val (`464` ảnh) & Test (`428` ảnh):** Đều đạt `Accuracy=1.0000, F1 Macro=1.0000`, latency `10.976 ms` (val) / `12.224 ms` (test).
   - **`val_stress` (`464` ảnh vuông `384x384` nghiêng/nền họa tiết):** Đạt `Accuracy=0.9547, Precision Macro=0.9617, Recall Macro=0.9547, F1 Macro=0.9551`, latency `19.114 ms` (`90°`: `1.0000`, `270°`: `0.9825`, `0°`: `0.9209`, `180°`: `0.9170`).
5. **Model 05 — Field Detection (`YOLOv8s`, 24 lớp):**
   - **Val (`171` ảnh):** `P=0.9931, R=0.9848, F1=0.9889, mAP@50=0.9877, mAP@50-95=0.7815`.
   - **Test (`172` ảnh, `1,491` instances):** `P=0.9837, R=0.9859, F1=0.9848, mAP@50=0.9843, mAP@50-95=0.7695`. **`22/24` lớp đạt `AP50 >= 0.9949`**, hai lớp thấp hơn là `address` (`AP50=0.7963, AP50-95=0.3434`) và `mrz` (`AP50=0.9380, AP50-95=0.6652`).
6. **Model 06 — Text Recognition (`VietOCR vgg_transformer`, 3 thử nghiệm):**
   - Sau thử nghiệm thăm dò `lr=3.0e-4` gây dao động sớm ở 2 epoch đầu, đã hạ `lr=5.0e-5` trong [`configs/training/vietocr_recognition.yaml`](configs/training/vietocr_recognition.yaml) để fine-tune ổn định.
   - **Val Tổng hợp (`1,653` mẫu = `1,153 id_card` + `500 vintext_rec`):**
     - `pretrained`: `CER=0.0493, WER=0.1221, EM=0.8034` (`cccd: 0.0025`, `bhyt: 0.0076`, `gplx: 0.0091`, nhưng `hc_rec_intl: 0.1349`, `vintext_rec: 0.3004`).
     - `mixed_non_pseudo`: `CER=0.0395, WER=0.1331, EM=0.7949` (`hc_rec_intl` cải thiện `0.1349 -> 0.0173`, `vintext_rec` `0.3004 -> 0.1942`, nhưng `gplx_rec` giảm `0.0091 -> 0.0273`).
     - **`domain_vn_id` (Selected):** `CER=0.0285, WER=0.0855, EM=0.8615, Char Acc=0.9715` (`cccd: 0.0025`, `bhyt: 0.0035`, `gplx: 0.0120`, `hc_rec_intl: 0.0270`, `vintext_rec: 0.1775`).
   - **Test `id_card` (`1,056` mẫu):** `pretrained` đạt `CER=0.0034, EM=0.9669`; `domain_vn_id` đạt `CER=0.0052, WER=0.0275, EM=0.9470, Char Acc=0.9948` (`bhyt: 0.0014 / EM=0.9836`, `cccd: 0.0060 / EM=0.9270`, `gplx: 0.0097 / EM=0.9281`).
   - **Probe cô lập `mrz_43char` (`80` mẫu):** `CER=0.4253` (`pretrained`) / `0.4651` (`domain_vn_id`), `EM=0.0000` trên tất cả thử nghiệm -> khẳng định phải xử lý MRZ ở Phase 6 bằng nhánh nhận diện ký tự OCR-B / hậu kiểm quy tắc hộ chiếu.
7. **Model 07 — KIE / NER (`PhoBERT vinai/phobert-base` vs `Rule+Regex`):**
   - `rule_regex_baseline`: Val (`616`) chỉ đạt `P=0.4869, R=0.4336, F1=0.4587, EM=0.0` (Test `F1=0.4564`), đạt `0.0` trên `five_years_date`, `initial_hospital`, `valid_from` và hay nhầm lẫn ngày tháng / địa chỉ.
   - `real_only` (`cccd + gplx`): Val (`386`) đạt `F1=0.9986, EM=0.9845`; Test (`400`) đạt `F1=0.9989, EM=0.9875`.
   - **`real_plus_synthetic` (Selected):** Hỗ trợ đủ cả `cccd`, `gplx`, `bhyt`, `hc`. **Val (`616`)** đạt `P=0.9996, R=0.9996, F1=0.9996, EM=0.9935` (`real_slice: F1=0.9993, EM=0.9896`; `synthetic_slice: F1=1.0, EM=1.0`). **Test (`630`, `5,182` entities)** đạt **`P=0.9988, R=0.9996, F1=0.9992, EM=0.9905`** (`real_slice: F1=0.9987, EM=0.9850`; `synthetic_slice: F1=1.0, EM=1.0`; `bhyt/hc/cccd/gplx F1` lần lượt `1.0000 / 1.0000 / 0.9997 / 0.9978`).

### 13.5. Phân tích Lỗi Dự đoán & Hướng Khắc phục Phase 6

Chi tiết mẫu lỗi (không chứa PII văn bản nhạy cảm) được tổng hợp tại [`runs/error_analysis.json`](runs/error_analysis.json):

- **Nhầm lẫn mặt sau CCCD chứa MRZ (`cccd_back` vs `intl_passport`):** Lỗi duy nhất trên tập test của `document_classification` (`1/229`) và trường hợp lỗi trên test của `field_detection` (`1/120` kiểm tra) đều rơi vào ảnh `cccd_*_mrz_test_0000.jpg` do vùng 3 dòng MRZ tương đồng thị giác với hộ chiếu. Cần ưu tiên kết hợp nhãn từ `document_detection` hoặc ngưỡng confidence hậu kiểm khi gặp dải MRZ TD1.
- **Lớp `address` & `mrz` trong Field Detection:** `address` chỉ đạt `test AP50=0.7963` (`AP50-95=0.3434`) do đa dạng số dòng trên GPLX/BHYT (`8` bbox ở test), trong khi `mrz` có tỷ lệ khung dẹt dài (`AP50-95=0.6652`). Phase 6 nên nới nhẹ padding theo chiều ngang khi crop vùng `address`/`mrz` trước khi đưa vào OCR.
- **Góc cực đoan trong Corner Detection (`7/99` mẫu lỗi test):** Các mẫu lỗi `shared_cor_test_corner_doc_*` đều là ảnh phối cảnh gắt hoặc mép thẻ sát biên ảnh; pipeline Phase 6 cần kiểm tra `order_valid` & tỷ lệ diện tích quad sau warp trước khi dùng ảnh chỉnh phẳng.
- **Orientation `val_stress` (`21/464` lỗi):** `17` mẫu `0°` (chủ yếu BHYT/synthetic) bị đoán nhầm thành `180°` và `4` mẫu `270°` sang `180°` khi loại bỏ hoàn toàn manh mối tỷ lệ khung (`384x384` vuông). Khi tích hợp thực tế có thể kiểm chứng nhanh hướng đọc OCR (số lượng ký tự đọc hợp lệ giữa `0°` và `180°`).
- **Hạn chế MRZ `43` ký tự trên VietOCR (`0/80`):** Không dùng trực tiếp checkpoint `VietOCR` cho dòng MRZ hộ chiếu/CCCD; tách luồng MRZ riêng bằng Tesseract/PaddleOCR chuẩn ASCII/OCR-B + kiểm tra checksum ICAO 9303 trong Phase 6.

### 13.6. Model Registry, Checkpoint & Dọn dẹp Workspace

- **Model Registry trung tâm:** [`models/model_registry.json`](models/model_registry.json) quản lý trọn bộ **7 model cards** (`models/<task>/model_card.json`) trỏ trực tiếp tới trọng số tốt nhất trong `runs/` kèm mã băm SHA-256 kiểm toàn vẹn (không nhân đôi file trọng số):
  1. `document_detection` -> `runs/document_detection/yolov8n_baseline/weights/best.pt` (`6.20 MB`)
  2. `document_classification` -> `runs/document_classification/yolov8n_cls_baseline/weights/best.pt` (`2.84 MB`)
  3. `corner_detection` -> `runs/corner_detection/yolov8n_pose_baseline/weights/best.pt` (`6.10 MB`)
  4. `orientation` -> `runs/orientation/yolov8n_cls_baseline/weights/best.pt` (`2.83 MB`)
  5. `field_detection` -> `runs/field_detection/yolov8s_baseline/weights/best.pt` (`21.48 MB`)
  6. `text_recognition` -> `runs/text_recognition/domain_vn_id/best.pth` (`144.76 MB`)
  7. `kie` -> `runs/kie/real_plus_synthetic/best_checkpoint` (`514.78 MB`)
- **Dọn dẹp tệp tạm an toàn:** Chạy [`scripts/data/cleanup_workspace.py`](scripts/data/cleanup_workspace.py) chế độ `--execute`, xóa an toàn thư mục tái tạo `scripts/training/__pycache__` (`0.02 MB`), giữ nguyên toàn bộ `datasets/`, `datasets/evaluation/end_to_end/`, `runs/` và `models/`. Đĩa trống hiện tại: **`64.71 GB`**.

### 13.7. Trạng thái Sẵn sàng cho Phase 6

Hệ thống đã hoàn tất đầy đủ **7 mô hình chuyên biệt**, đồng bộ `model_registry.json`, đối chứng rõ baseline, và cô lập các điểm yếu thực nghiệm để xử lý ở tầng hậu kiểm & điều phối pipeline. Toàn bộ tập [`datasets/evaluation/end_to_end`](datasets/evaluation/end_to_end) vẫn chưa chạm tới trong huấn luyện/chọn checkpoint và sẵn sàng làm thước đo end-to-end khách quan cho Phase 6.
