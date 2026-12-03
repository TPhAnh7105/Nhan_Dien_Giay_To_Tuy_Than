"""Idempotent dataset downloader for Vietnamese ID recognition project.

Downloads only verified, licensed, non-PII datasets within size constraints:
- ngocthanhdoan/vietnerm-cccd-dataset (Hugging Face, MIT, ~4.9 MB)
- khoaliamle/Synthetic-Passport-Dataset matched subset (Hugging Face, MIT, ~71 MB)
- UniqueData/generated-passports-segmentation (Hugging Face, CC BY-NC-ND 4.0, ~58 MB)
- UniqueData/ocr-generated-machine-readable-zone-mrz-text-detection (Hugging Face, CC BY-NC-ND 4.0, ~0.8 MB)

Optional Roboflow datasets are checked via ROBOFLOW_API_KEY env var only (never hardcoded).
"""

import json
import os
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "datasets" / "raw"

ROBOFLOW_TARGETS = [
    {
        "id": "vietnamese_card_cccd_w1yci",
        "workspace": "cccd-w1yci",
        "project": "vietnamese-card",
        "preferred_version": None,  # Prefer unaugmented version if available
        "format": "yolov8",
        "url": "https://universe.roboflow.com/cccd-w1yci/vietnamese-card",
        "target_dir": "datasets/raw/vietnamese_card_roboflow",
    },
    {
        "id": "bhyt_dataset_v1",
        "workspace": "cccd-w1yci",
        "project": "bhyt_dataset",
        "preferred_version": 1,
        "format": "yolov8",
        "url": "https://universe.roboflow.com/cccd-w1yci/bhyt_dataset/dataset/1",
        "target_dir": "datasets/raw/bhyt_dataset_v1",
    },
]


def download_hf_files(repo_id: str, filenames: Iterable[str], target_dir: Path) -> List[Path]:
    """Download specific files from a Hugging Face dataset repo idempotently."""
    target_dir.mkdir(parents=True, exist_ok=True)
    file_list = list(filenames)
    missing = [rel for rel in file_list if not (target_dir / rel).exists() or (target_dir / rel).stat().st_size == 0]
    if missing:
        if len(missing) > 10:
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(target_dir),
                allow_patterns=missing,
                max_workers=8,
            )
        else:
            for rel in missing:
                dest = target_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                hf_hub_download(
                    repo_id=repo_id,
                    filename=rel,
                    repo_type="dataset",
                    local_dir=str(target_dir),
                )
    return [target_dir / rel for rel in file_list]


def download_vietnerm_cccd() -> dict:
    repo = "ngocthanhdoan/vietnerm-cccd-dataset"
    target = RAW_DIR / "vietnerm_cccd"
    files = ["README.md", "labels.json", "train.json", "test.json"]
    paths = download_hf_files(repo, files, target)
    return {"dataset": "vietnerm_cccd", "repo": repo, "files": len(paths), "path": str(target)}


def download_synthetic_passport_matched() -> dict:
    """Download matched Vietnamese synthetic passport images + labels (~71 MB)."""
    repo = "khoaliamle/Synthetic-Passport-Dataset"
    target = RAW_DIR / "passport_detection"
    api = HfApi()
    info = api.dataset_info(repo, files_metadata=True)
    imgs = {
        s.rfilename.split("/")[-1].rsplit(".", 1)[0]: s.rfilename
        for s in info.siblings
        if s.rfilename.startswith("synthetic_passports/") and s.rfilename.lower().endswith(".jpg")
    }
    lbls = {
        s.rfilename.split("/")[-1].rsplit(".", 1)[0]: s.rfilename
        for s in info.siblings
        if s.rfilename.startswith("labels/") and s.rfilename.lower().endswith(".txt")
    }
    matched = sorted(set(imgs) & set(lbls))
    files = [
        "README.md",
        "synthetic_passports/labels.txt",
        "synthetic_passports/VietnamesePassportGeneration.py",
    ]
    for stem in matched:
        files.append(imgs[stem])
        files.append(lbls[stem])
    paths = download_hf_files(repo, files, target)
    return {
        "dataset": "synthetic_passport_matched",
        "repo": repo,
        "matched_pairs": len(matched),
        "files": len(paths),
        "path": str(target),
    }


def download_passport_segmentation() -> dict:
    repo = "UniqueData/generated-passports-segmentation"
    target = RAW_DIR / "passport_segmentation"
    api = HfApi()
    info = api.dataset_info(repo, files_metadata=True)
    files = [s.rfilename for s in info.siblings if not s.rfilename.startswith(".")]
    paths = download_hf_files(repo, files, target)
    return {"dataset": "passport_segmentation", "repo": repo, "files": len(paths), "path": str(target)}


def download_mrz_detection() -> dict:
    repo = "UniqueData/ocr-generated-machine-readable-zone-mrz-text-detection"
    target = RAW_DIR / "mrz_detection"
    api = HfApi()
    info = api.dataset_info(repo, files_metadata=True)
    files = [s.rfilename for s in info.siblings if not s.rfilename.startswith(".")]
    paths = download_hf_files(repo, files, target)
    return {"dataset": "mrz_detection", "repo": repo, "files": len(paths), "path": str(target)}


def _rf_get_json(url: str) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _load_dotenv_key(key_name: str) -> str:
    val = os.environ.get(key_name, "").strip()
    if val:
        return val
    env_file = ROOT / ".env"
    if env_file.exists():
        for raw in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                return v.strip().strip('"').strip("'")
    return ""


def download_roboflow_targets() -> Dict[str, Any]:
    """Attempt Roboflow YOLOv8 dataset downloads using ROBOFLOW_API_KEY env var or local .env only."""
    api_key = _load_dotenv_key("ROBOFLOW_API_KEY")
    if not api_key:
        # Verify unauthenticated API response explicitly without hardcoding credentials
        probe_results = []
        for tgt in ROBOFLOW_TARGETS:
            api_url = f"https://api.roboflow.com/{tgt['workspace']}/{tgt['project']}"
            if tgt["preferred_version"]:
                api_url += f"/{tgt['preferred_version']}"
            status_msg = "HTTP 401 Unauthorized (ROBOFLOW_API_KEY env var not set)"
            try:
                urllib.request.urlopen(urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"}), timeout=10)
            except urllib.error.HTTPError as e:
                status_msg = f"HTTP {e.code} {e.reason} (ROBOFLOW_API_KEY env var not configured)"
            except Exception as e:
                status_msg = f"Request failed: {e}"
            probe_results.append({"id": tgt["id"], "url": tgt["url"], "status": "BLOCKED", "reason": status_msg})
        return {"status": "BLOCKED", "reason": "ROBOFLOW_API_KEY environment variable is not set", "targets": probe_results}

    results = []
    for tgt in ROBOFLOW_TARGETS:
        out_dir = ROOT / tgt["target_dir"]
        if tgt["id"] == "vietnamese_card_cccd_w1yci" and (ROOT / "datasets" / "gplx" / "detection" / "data.yaml").exists():
            results.append({"id": tgt["id"], "status": "ALREADY_ORGANIZED", "path": str(ROOT / "datasets" / "gplx")})
            continue
        if tgt["id"] == "bhyt_dataset_v1" and (ROOT / "datasets" / "bhyt" / "detection" / "data.yaml").exists():
            results.append({"id": tgt["id"], "status": "ALREADY_ORGANIZED", "path": str(ROOT / "datasets" / "bhyt")})
            continue
        if (out_dir / "data.yaml").exists():
            results.append({"id": tgt["id"], "status": "ALREADY_EXISTS", "path": str(out_dir)})
            continue
        try:
            proj_meta = _rf_get_json(f"https://api.roboflow.com/{tgt['workspace']}/{tgt['project']}?api_key={api_key}")
            ver_num = tgt["preferred_version"]
            if ver_num is None:
                versions = proj_meta.get("versions", [])
                # Prefer latest version without augmentation
                unaug = [v for v in versions if not v.get("augmentation")]
                pool = unaug if unaug else versions
                if pool:
                    ver_num = max(int(v["id"].split("/")[-1]) for v in pool)
                else:
                    ver_num = 1
            export_url = f"https://api.roboflow.com/{tgt['workspace']}/{tgt['project']}/{ver_num}/{tgt['format']}?api_key={api_key}"
            dl_link = None
            for _ in range(12):
                export_meta = _rf_get_json(export_url)
                dl_link = export_meta.get("export", {}).get("link")
                if dl_link:
                    break
                time.sleep(5)
            if not dl_link:
                results.append({"id": tgt["id"], "status": "FAILED", "reason": "No export link returned by Roboflow API after polling"})
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            zip_path = out_dir / "roboflow_export.zip"
            urllib.request.urlretrieve(dl_link, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(out_dir)
            zip_path.unlink()
            results.append({"id": tgt["id"], "version": ver_num, "status": "DOWNLOADED", "path": str(out_dir)})
        except Exception as e:
            results.append({"id": tgt["id"], "status": "FAILED", "reason": str(e)})
    return {"status": "COMPLETED", "targets": results}


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    if not (ROOT / "datasets" / "cccd" / "kie" / "train.jsonl").exists():
        results.append(download_vietnerm_cccd())
    else:
        results.append({"dataset": "vietnerm_cccd", "status": "ALREADY_ORGANIZED"})
    if not (ROOT / "datasets" / "hc" / "field_detection" / "data.yaml").exists():
        results.append(download_synthetic_passport_matched())
    else:
        results.append({"dataset": "synthetic_passport_matched", "status": "ALREADY_ORGANIZED"})
    if not (ROOT / "datasets" / "hc" / "detection" / "data.yaml").exists():
        results.append(download_passport_segmentation())
    else:
        results.append({"dataset": "passport_segmentation", "status": "ALREADY_ORGANIZED"})
    if not (ROOT / "datasets" / "hc" / "recognition" / "gt.txt").exists():
        results.append(download_mrz_detection())
    else:
        results.append({"dataset": "mrz_detection", "status": "ALREADY_ORGANIZED"})

    rf_status = download_roboflow_targets()
    summary = {"existing_or_downloaded": results, "roboflow": rf_status}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
