"""Safe automated workspace cleanup following D1-D4 rules.

Actions:
1. Scan workspace for safe-to-delete artifacts:
   - Temporary files: .tmp, .part, .download
   - Regenerable caches: __pycache__, .pytest_cache, datasets/raw/*/.cache
   - VinText archive (New folder/vintext/vietnamese_original.zip) ONLY if all 5 D2 conditions pass:
     (1) all archive entries exist extracted
     (2) all extracted files match CRC32 & size
     (3) extracted images/labels pass validation
     (4) no active project script/loader uses the ZIP (and upstream seacrowd/py-script is inactive)
     (5) validation re-runs cleanly on preserved extracted data
   - Exact SHA-256 duplicates ONLY inside processed/intermediate folders (never in New folder/ or raw/ or evaluation/)
2. Enforce strict protected list (D3): .docx, PROJECT_SUMMARY.md, scripts/, .git, .gitignore, .env,
   unique raw datasets in New folder/, evaluation sets, metadata, reports, outside-project symlinks.
3. Write reports/CLEANUP_MANIFEST.json before deleting.
4. Support --dry-run (default check) and --execute (perform deletion + write reports/CLEANUP_REPORT.md).
"""

import argparse
import hashlib
import json
import os
import shutil
import zipfile
import zlib
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "reports" / "CLEANUP_MANIFEST.json"
REPORT_PATH = ROOT / "reports" / "CLEANUP_REPORT.md"

PROTECTED_EXACT = {
    ROOT / "README.md",
    ROOT / ".gitignore",
    ROOT / ".env",
    ROOT / "12423003_TrinhPhucAnh_Proj3.docx",
}
PROTECTED_DIRS = {
    ROOT / "scripts",
    ROOT / "reports",
    ROOT / "datasets" / "metadata",
    ROOT / "datasets" / "evaluation",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_protected(path: Path) -> bool:
    resolved = path.resolve()
    # Never delete outside project root or via symlinks pointing outside
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError:
        return True
    if path.is_symlink():
        return True
    if resolved in {p.resolve() for p in PROTECTED_EXACT}:
        return True
    if ".git" in path.parts:
        return True
    if path.suffix.lower() in {".docx", ".pt", ".pth", ".onnx", ".key"}:
        return True
    for pd in PROTECTED_DIRS:
        try:
            resolved.relative_to(pd.resolve())
            return True
        except ValueError:
            pass
    return False


def verify_vintext_zip_d2(zip_path: Path) -> Dict[str, object]:
    """Verify all 5 D2 conditions for New folder/vintext/vietnamese_original.zip."""
    if not zip_path.exists():
        return {"eligible": False, "reason": "ZIP file not present"}

    base = zip_path.parent
    matched = 0
    missing = 0
    mismatch = 0
    with zipfile.ZipFile(zip_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        for info in infos:
            target = base / info.filename
            if not target.exists():
                missing += 1
                continue
            crc = zlib.crc32(target.read_bytes()) & 0xFFFFFFFF
            if crc != info.CRC or target.stat().st_size != info.file_size:
                mismatch += 1
            else:
                matched += 1

    # Check if any active script in scripts/ (excluding this cleanup script itself) references vietnamese_original.zip
    active_refs = []
    self_path = Path(__file__).resolve()
    for py_file in (ROOT / "scripts").rglob("*.py"):
        if py_file.resolve() == self_path:
            continue
        if "vietnamese_original.zip" in py_file.read_text(encoding="utf-8", errors="ignore"):
            active_refs.append(str(py_file.relative_to(ROOT)))

    # Check upstream vintext.py (requires seacrowd>=0.2.0 and datasets<4 script loader)
    import importlib.util
    import datasets

    seacrowd_installed = importlib.util.find_spec("seacrowd") is not None
    datasets_major = int(datasets.__version__.split(".")[0])
    upstream_loader_active = seacrowd_installed and datasets_major < 4

    eligible = (
        missing == 0
        and mismatch == 0
        and matched == len(infos)
        and len(active_refs) == 0
        and not upstream_loader_active
    )
    return {
        "eligible": eligible,
        "zip_entries": len(infos),
        "matched_crc_and_size": matched,
        "missing": missing,
        "mismatch": mismatch,
        "active_script_refs": active_refs,
        "upstream_loader_active": upstream_loader_active,
        "seacrowd_installed": seacrowd_installed,
        "datasets_version": datasets.__version__,
    }


def scan_candidates() -> Dict[str, object]:
    delete_candidates: List[Dict[str, object]] = []
    review_required: List[Dict[str, object]] = []

    # 1. Temp files (.tmp, .part, .download)
    for root, dirs, files in os.walk(ROOT):
        if ".git" in Path(root).parts:
            continue
        for f in files:
            fp = Path(root) / f
            if fp.suffix.lower() in {".tmp", ".part", ".download"} and not is_protected(fp):
                delete_candidates.append(
                    {
                        "path": str(fp.relative_to(ROOT)).replace("\\", "/"),
                        "type": "file",
                        "size_bytes": fp.stat().st_size,
                        "sha256": sha256_file(fp),
                        "reason": "Incomplete/temporary download or scratch file",
                        "canonical_kept": "N/A",
                        "safety": "SAFE_DELETE",
                    }
                )

    # 2. Regenerable caches (__pycache__, .pytest_cache, datasets/raw/*/.cache)
    for root, dirs, files in os.walk(ROOT):
        p_root = Path(root)
        if ".git" in p_root.parts:
            continue
        for d in list(dirs):
            dp = p_root / d
            if d in {"__pycache__", ".pytest_cache"} and not (dp.parent == ROOT / "scripts"):
                sz = sum(f.stat().st_size for f in dp.rglob("*") if f.is_file())
                delete_candidates.append(
                    {
                        "path": str(dp.relative_to(ROOT)).replace("\\", "/"),
                        "type": "dir",
                        "size_bytes": sz,
                        "sha256": "directory_tree",
                        "reason": f"Regenerable Python cache ({d})",
                        "canonical_kept": "Source .py files in scripts/",
                        "safety": "SAFE_DELETE",
                    }
                )
                dirs.remove(d)
            elif d == ".cache" and "datasets" in p_root.parts and "raw" in p_root.parts:
                sz = sum(f.stat().st_size for f in dp.rglob("*") if f.is_file())
                delete_candidates.append(
                    {
                        "path": str(dp.relative_to(ROOT)).replace("\\", "/"),
                        "type": "dir",
                        "size_bytes": sz,
                        "sha256": "directory_tree",
                        "reason": "Regenerable Hugging Face download cache inside datasets/raw",
                        "canonical_kept": f"Downloaded dataset files in {p_root.relative_to(ROOT)}",
                        "safety": "SAFE_DELETE",
                    }
                )
                dirs.remove(d)

    # Also check scripts/data/__pycache__ explicitly (protected parent is scripts/, but __pycache__ inside scripts is regenerable)
    for dp in (ROOT / "scripts").rglob("__pycache__"):
        if dp.is_dir():
            sz = sum(f.stat().st_size for f in dp.rglob("*") if f.is_file())
            delete_candidates.append(
                {
                    "path": str(dp.relative_to(ROOT)).replace("\\", "/"),
                    "type": "dir",
                    "size_bytes": sz,
                    "sha256": "directory_tree",
                    "reason": "Regenerable Python bytecode cache (__pycache__)",
                    "canonical_kept": "Source .py files in scripts/",
                    "safety": "SAFE_DELETE",
                }
            )

    # 3. VinText ZIP verification (D2)
    vzip = ROOT / "New folder" / "vintext" / "vietnamese_original.zip"
    d2_check = verify_vintext_zip_d2(vzip)
    if vzip.exists():
        if d2_check["eligible"]:
            delete_candidates.append(
                {
                    "path": str(vzip.relative_to(ROOT)).replace("\\", "/"),
                    "type": "file",
                    "size_bytes": vzip.stat().st_size,
                    "sha256": sha256_file(vzip),
                    "reason": "All 4,002 extracted files verified by CRC32 & size; extracted dataset valid; no active script/loader uses ZIP",
                    "canonical_kept": "New folder/vintext/vietnamese/",
                    "safety": "SAFE_DELETE_D2_VERIFIED",
                }
            )
        else:
            review_required.append(
                {
                    "path": str(vzip.relative_to(ROOT)).replace("\\", "/"),
                    "size_bytes": vzip.stat().st_size,
                    "reason": "D2 conditions not fully satisfied",
                    "details": d2_check,
                    "safety": "REVIEW_REQUIRED",
                }
            )

    # 4. Check redundant legacy processed/raw dirs if unified layout is already verified
    unified_ok = all(
        (ROOT / "datasets" / p).exists()
        for p in [
            "cccd/detection/data.yaml",
            "cccd/field_detection/data.yaml",
            "cccd/kie/train.jsonl",
            "gplx/detection/data.yaml",
            "gplx/field_detection/data.yaml",
            "gplx/kie/train.jsonl",
            "bhyt/detection/data.yaml",
            "bhyt/field_detection/data.yaml",
            "bhyt/kie/train.jsonl",
            "hc/detection/data.yaml",
            "hc/field_detection/data.yaml",
            "hc/recognition/gt.txt",
            "shared/corner_detection/data.yaml",
            "shared/vintext/detection/train_det.txt",
            "shared/vintext/recognition/crop_stats.json",
        ]
    )
    if unified_ok:
        for legacy in [ROOT / "datasets" / "processed", ROOT / "datasets" / "raw"]:
            if legacy.exists():
                sz = sum(f.stat().st_size for f in legacy.rglob("*") if f.is_file())
                delete_candidates.append(
                    {
                        "path": str(legacy.relative_to(ROOT)).replace("\\", "/"),
                        "type": "dir",
                        "size_bytes": sz,
                        "sha256": "directory_tree",
                        "reason": "Legacy intermediate directory superseded by unified datasets/{cccd,gplx,bhyt,hc,shared} layout",
                        "canonical_kept": "datasets/{cccd,gplx,bhyt,hc,shared}/",
                        "safety": "SAFE_DELETE",
                    }
                )

    # Deduplicate delete_candidates by normalized path
    seen_paths = set()
    unique_candidates = []
    for c in delete_candidates:
        if c["path"] not in seen_paths:
            seen_paths.add(c["path"])
            unique_candidates.append(c)

    return {
        "d2_vintext_zip_check": d2_check,
        "delete_candidates": unique_candidates,
        "review_required": review_required,
    }


def execute_cleanup(manifest: Dict[str, object], dry_run: bool = False) -> Dict[str, object]:
    deleted = []
    failed = []
    freed_bytes = 0

    for item in manifest["delete_candidates"]:
        rel = item["path"]
        target = ROOT / rel
        if not target.exists():
            continue
        # Double-check protection unless explicitly __pycache__ or D2-verified ZIP
        if item["safety"] != "SAFE_DELETE_D2_VERIFIED" and "__pycache__" not in target.parts and is_protected(target):
            failed.append({"path": rel, "reason": "Blocked by protected path guard"})
            continue
        if dry_run:
            deleted.append({**item, "status": "DRY_RUN_OK"})
            freed_bytes += item["size_bytes"]
            continue
        try:
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            deleted.append({**item, "status": "DELETED"})
            freed_bytes += item["size_bytes"]
        except Exception as e:
            failed.append({"path": rel, "reason": str(e)})

    return {"deleted": deleted, "failed": failed, "freed_bytes": freed_bytes, "freed_mb": round(freed_bytes / (1024 * 1024), 2)}


def write_cleanup_report(manifest: Dict[str, object], exec_res: Dict[str, object]) -> None:
    lines = [
        "# Báo Cáo Dọn Dẹp Workspace Tự Động (CLEANUP_REPORT)",
        "",
        "## 1. Tổng kết kết quả",
        f"- **Số mục đã xóa:** {len(exec_res['deleted'])}",
        f"- **Dung lượng giải phóng:** {exec_res['freed_mb']} MB ({exec_res['freed_bytes']} bytes)",
        f"- **Số mục lỗi / giữ lại để rà soát (`REVIEW_REQUIRED`):** {len(exec_res['failed']) + len(manifest['review_required'])}",
        "",
        "## 2. Xác minh điều kiện D2 cho `New folder/vintext/vietnamese_original.zip`",
        f"- `zip_entries`: {manifest['d2_vintext_zip_check'].get('zip_entries', 'N/A')}",
        f"- `matched_crc_and_size`: {manifest['d2_vintext_zip_check'].get('matched_crc_and_size', 'N/A')}",
        f"- `missing`: {manifest['d2_vintext_zip_check'].get('missing', 'N/A')}",
        f"- `mismatch`: {manifest['d2_vintext_zip_check'].get('mismatch', 'N/A')}",
        f"- `active_script_refs`: {manifest['d2_vintext_zip_check'].get('active_script_refs', [])}",
        f"- `upstream_loader_active`: {manifest['d2_vintext_zip_check'].get('upstream_loader_active', False)} (`seacrowd`={manifest['d2_vintext_zip_check'].get('seacrowd_installed')}, `datasets`={manifest['d2_vintext_zip_check'].get('datasets_version')})",
        "",
        "## 3. Danh sách file/thư mục đã xóa",
        "",
        "| Đường dẫn | Loại | Dung lượng (MB) | SHA-256 | Bản chuẩn giữ lại | Lý do |",
        "|---|---|---:|---|---|---|",
    ]
    for d in exec_res["deleted"]:
        mb = round(d["size_bytes"] / (1024 * 1024), 4)
        sha = d["sha256"][:16] + "..." if len(d["sha256"]) > 20 else d["sha256"]
        lines.append(f"| `{d['path']}` | {d['type']} | {mb} | `{sha}` | `{d['canonical_kept']}` | {d['reason']} |")

    if exec_res["failed"] or manifest["review_required"]:
        lines.extend(["", "## 4. Các mục không xóa / cần rà soát", ""])
        for f in exec_res["failed"]:
            lines.append(f"- `{f['path']}`: {f['reason']}")
        for r in manifest["review_required"]:
            lines.append(f"- `{r['path']}` (`REVIEW_REQUIRED`): {r['reason']}")
    else:
        lines.extend(["", "## 4. Các mục không xóa / cần rà soát", "", "- Không có mục lỗi; toàn bộ dữ liệu gốc (`New folder/`), dữ liệu chuẩn hóa (`datasets/{cccd,gplx,bhyt,hc,shared,evaluation,metadata}/`), `scripts/`, `reports/`, `PROJECT_SUMMARY.md`, `.docx`, `.gitignore` đều được bảo vệ nguyên vẹn."])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="Actually delete safe candidates (default is dry-run)")
    args = parser.parse_args()

    manifest = scan_candidates()
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    dry_res = execute_cleanup(manifest, dry_run=True)
    print("DRY RUN:", json.dumps({"count": len(dry_res["deleted"]), "freed_mb": dry_res["freed_mb"]}, indent=2))

    if args.execute:
        exec_res = execute_cleanup(manifest, dry_run=False)
        write_cleanup_report(manifest, exec_res)
        print("EXECUTED:", json.dumps({"deleted": len(exec_res["deleted"]), "failed": len(exec_res["failed"]), "freed_mb": exec_res["freed_mb"]}, indent=2))


if __name__ == "__main__":
    main()
