"""Production VietOCR Text Recognition Trainer & Multi-Experiment Evaluator (Phase 5).

Supports:
- Mode `pretrained`: zero-shot evaluation of `vgg_transformer.pth`
- Mode `mixed_non_pseudo`: balanced VinText (capped) + `hc_rec_intl` fine-tuning
- Mode `domain_vn_id`: balanced `vn_id_real` (cccd+gplx+bhyt) + VinText replay fine-tuning

Features:
- Pure PyTorch loop (no `imgaug`, no LMDB disk duplication)
- Automatic CUDA OOM recovery (halves batch size), resume from `last.pth`, AMP FP16
- Tokenizer / padding mask / teacher forcing / CrossEntropy verification
- Per-document-type evaluation (`cccd_rec`, `gplx_rec`, `bhyt_rec`, `hc_rec_intl`,
  and isolated `mrz_synthetic_43char`), computing CER, WER, Character Accuracy,
  Exact Match, Latency (ms/crop), Peak VRAM, Model Size, and privacy-safe failed IDs.
"""

import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch
import yaml
from PIL import Image
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, Sampler
from vietocr.optim.labelsmoothingloss import LabelSmoothingLoss
from vietocr.tool.config import Cfg
from vietocr.tool.translate import build_model, process_image, resize, translate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.training.augmentations import OcrTrainAugmenter
from scripts.training.metrics import compute_ocr_metrics


def find_cached_vietocr_weights(name: str) -> str:
    temp_dir = Path(os.getenv("LOCALAPPDATA", "")) / "Temp"
    cand = temp_dir / f"{name}.pth"
    return str(cand) if cand.exists() else ""


def load_ocr_pairs(
    gt_paths: List[Tuple[Path, int]],  # (path, max_cap or 0)
    data_root: Path,
    vocab: Any,
    seed: int = 42,
) -> List[Tuple[str, str, str]]:
    """Return list of (rel_path, clean_text, source_tag)."""
    rng = random.Random(seed)
    all_items: List[Tuple[str, str, str]] = []
    for gt_p, cap in gt_paths:
        if not gt_p.exists():
            continue
        items: List[Tuple[str, str, str]] = []
        for ln in gt_p.read_text(encoding="utf-8").splitlines():
            if "\t" not in ln:
                continue
            rel, txt = ln.split("\t", 1)
            txt = unicodedata.normalize("NFC", txt.strip())
            clean_txt = "".join(c for c in txt if c in vocab.c2i)
            if not clean_txt:
                continue
            if (data_root / rel).exists():
                # rel looks like images/{split}/{source_dataset}/file
                parts = Path(rel).parts
                src_tag = parts[2] if len(parts) >= 3 else gt_p.stem
                items.append((rel, clean_txt, src_tag))
        if cap > 0 and len(items) > cap:
            rng.shuffle(items)
            items = items[:cap]
        all_items.extend(items)
    return all_items


class OcrPairDataset(Dataset):
    def __init__(
        self,
        items: List[Tuple[str, str, str]],
        data_root: Path,
        vocab: Any,
        image_height: int = 32,
        image_min_width: int = 32,
        image_max_width: int = 512,
        transform: Any = None,
    ) -> None:
        self.samples = items
        self.data_root = data_root
        self.vocab = vocab
        self.image_height = image_height
        self.image_min_width = image_min_width
        self.image_max_width = image_max_width
        self.transform = transform

        self.cluster_indices: Dict[int, List[int]] = defaultdict(list)
        for i, (rel, _, _) in enumerate(self.samples):
            with Image.open(self.data_root / rel) as im:
                w, h = im.size
            nw, _ = resize(w, h, self.image_height, self.image_min_width, self.image_max_width)
            self.cluster_indices[nw].append(i)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rel, txt, src_tag = self.samples[idx]
        with Image.open(self.data_root / rel) as im:
            rgb = im.convert("RGB")
            if self.transform is not None:
                rgb = self.transform(rgb)
            arr = process_image(rgb, self.image_height, self.image_min_width, self.image_max_width)
        word = self.vocab.encode(txt)
        return {"img": arr, "word": word, "text": txt, "rel": rel, "source": src_tag}


class WidthBucketSampler(Sampler):
    def __init__(self, cluster_indices: Dict[int, List[int]], batch_size: int, shuffle: bool = True) -> None:
        self.cluster_indices = cluster_indices
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        batches = []
        for _, idxs in self.cluster_indices.items():
            lst = list(idxs)
            if self.shuffle:
                random.shuffle(lst)
            for i in range(0, len(lst), self.batch_size):
                batches.append(lst[i : i + self.batch_size])
        if self.shuffle:
            random.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return sum((len(v) + self.batch_size - 1) // self.batch_size for v in self.cluster_indices.values())


def collate_ocr_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    max_len = max(len(x["word"]) for x in batch)
    imgs, tgt_inputs, masks, texts, rels, srcs = [], [], [], [], [], []
    for x in batch:
        imgs.append(x["img"])
        w = x["word"]
        l = len(w)
        tgt_inputs.append(np.concatenate([w, np.zeros(max_len - l, dtype=np.int64)]))
        one_len = max(0, l - 1)
        tw = np.concatenate([np.ones(one_len, dtype=np.float32), np.zeros(max_len - one_len, dtype=np.float32)])
        masks.append(tw == 0)
        texts.append(x["text"])
        rels.append(x["rel"])
        srcs.append(x["source"])

    tgt_input_t = np.array(tgt_inputs, dtype=np.int64).T  # T x B (<sos> .. <eos>)
    tgt_output = np.roll(tgt_input_t, -1, axis=0).T       # B x T (shifted next token)
    tgt_output[:, -1] = 0
    return {
        "img": torch.tensor(np.array(imgs, dtype=np.float32)),
        "tgt_input": torch.tensor(tgt_input_t, dtype=torch.long),
        "tgt_output": torch.tensor(tgt_output, dtype=torch.long),
        "tgt_padding_mask": torch.tensor(np.array(masks), dtype=torch.bool),
        "texts": texts,
        "rels": rels,
        "sources": srcs,
    }


def evaluate_ocr_items(
    model: Any,
    vocab: Any,
    items: List[Tuple[str, str, str]],
    data_root: Path,
    vcfg: Dict[str, Any],
    device: torch.device,
    batch_size: int,
    max_decode_len: int,
) -> Dict[str, Any]:
    if not items:
        return {"samples": 0}
    ds = OcrPairDataset(
        items, data_root, vocab,
        vcfg["dataset"]["image_height"], vcfg["dataset"]["image_min_width"], vcfg["dataset"]["image_max_width"],
        transform=None,
    )
    loader = DataLoader(ds, batch_sampler=WidthBucketSampler(ds.cluster_indices, batch_size, False), collate_fn=collate_ocr_batch, num_workers=0)
    criterion = LabelSmoothingLoss(len(vocab), padding_idx=vocab.pad, smoothing=0.1)
    model.eval()
    tot_loss = 0.0
    steps = 0
    preds_all, refs_all, srcs_all, rels_all = [], [], [], []
    inf_ms = 0.0

    with torch.no_grad():
        for batch in loader:
            img = batch["img"].to(device, non_blocking=True)
            tgt_in = batch["tgt_input"].to(device, non_blocking=True)
            tgt_out = batch["tgt_output"].to(device, non_blocking=True)
            pad_mask = batch["tgt_padding_mask"].to(device, non_blocking=True)
            out = model(img, tgt_in, tgt_key_padding_mask=pad_mask)
            loss = criterion(out.view(-1, out.size(2)), tgt_out.view(-1))
            tot_loss += float(loss.item())
            steps += 1

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = time.perf_counter()
            dec_ids, _ = translate(img, model, max_seq_length=max_decode_len)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            inf_ms += (time.perf_counter() - ts) * 1000.0
            preds_all.extend(vocab.batch_decode(dec_ids.tolist()))
            refs_all.extend(batch["texts"])
            srcs_all.extend(batch["sources"])
            rels_all.extend(batch["rels"])

    overall = compute_ocr_metrics(preds_all, refs_all)
    overall["char_accuracy"] = round(max(0.0, 1.0 - overall["cer"]), 4)
    overall["loss"] = round(tot_loss / max(1, steps), 4)
    overall["latency_ms_per_img"] = round(inf_ms / max(1, len(refs_all)), 3)

    # Breakdown by doc_type / source_dataset (zero PII text logged)
    by_src: Dict[str, Tuple[List[str], List[str]]] = defaultdict(lambda: ([], []))
    failed_samples = []
    for p, r, s, rel in zip(preds_all, refs_all, srcs_all, rels_all):
        by_src[s][0].append(p)
        by_src[s][1].append(r)
        if p.strip() != r.strip():
            failed_samples.append({"rel_path": rel, "source": s, "ref_len": len(r), "pred_len": len(p)})

    per_source = {}
    for s, (sp_p, sp_r) in sorted(by_src.items()):
        sm = compute_ocr_metrics(sp_p, sp_r)
        sm["char_accuracy"] = round(max(0.0, 1.0 - sm["cer"]), 4)
        per_source[s] = sm

    return {
        "overall": overall,
        "per_source": per_source,
        "failed_count": len(failed_samples),
        "failed_samples_no_pii": failed_samples[:25],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--experiment", choices=["pretrained", "mixed_non_pseudo", "domain_vn_id"], default="domain_vn_id")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--vintext-cap", type=int, default=1500)
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()

    u_cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    seed = int(u_cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    base_name = u_cfg.get("base_config", "vgg_transformer")
    vcfg = Cfg.load_config_from_name(base_name)
    device_str = u_cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    vcfg["device"] = device_str
    vcfg["dataset"]["image_height"] = u_cfg.get("image_height", 32)
    vcfg["dataset"]["image_min_width"] = u_cfg.get("image_min_width", 32)
    vcfg["dataset"]["image_max_width"] = u_cfg.get("image_max_width", 512)

    data_root = ROOT / "training_data" / "text_recognition"
    model, vocab = build_model(vcfg)
    cached_pth = find_cached_vietocr_weights(base_name)
    if cached_pth:
        model.load_state_dict(torch.load(cached_pth, map_location=device), strict=False)

    # Verify tokenizer / vocab / teacher-forcing tensor conventions on synthetic dummy string
    enc_check = vocab.encode("CỘNG HÒA")
    assert enc_check[0] == vocab.go and enc_check[-1] == vocab.eos and vocab.decode(enc_check) == "CỘNG HÒA"

    exp_tag = args.experiment + ("_smoke" if args.smoke else "")
    out_dir = ROOT / "runs" / "text_recognition" / exp_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_size = args.batch_size if args.batch_size is not None else int(u_cfg.get("batch_size", 16))
    max_dec = int(u_cfg.get("max_decode_len", 128))

    # Build clean validation & test item pools (domain ID cards + isolated MRZ)
    val_id_items = load_ocr_pairs([(data_root / "id_card_val_gt.txt", 0)], data_root, vocab, seed)
    test_id_items = load_ocr_pairs([(data_root / "id_card_test_gt.txt", 0)], data_root, vocab, seed)
    val_vintext_sample = load_ocr_pairs([(data_root / "all_val_gt.txt", 300)], data_root, vocab, seed)
    # Filter only vintext from all_val_gt
    vintext_val_only = [it for it in load_ocr_pairs([(data_root / "all_val_gt.txt", 0)], data_root, vocab, seed) if it[2] == "vintext_rec"][:500]
    mrz_43_all = load_ocr_pairs([
        (data_root / "mrz_synthetic_43char_train_gt.txt", 0),
        (data_root / "mrz_synthetic_43char_val_gt.txt", 0),
        (data_root / "mrz_synthetic_43char_test_gt.txt", 0),
    ], data_root, vocab, seed)

    if args.experiment == "pretrained":
        val_m = evaluate_ocr_items(model, vocab, val_id_items + vintext_val_only, data_root, vcfg, device, batch_size, max_dec)
        test_m = evaluate_ocr_items(model, vocab, test_id_items, data_root, vcfg, device, batch_size, max_dec) if args.eval_test else {}
        mrz_probe = evaluate_ocr_items(model, vocab, mrz_43_all, data_root, vcfg, device, batch_size, max_dec) if args.eval_test else {}
        summary = {
            "task": "text_recognition",
            "experiment": args.experiment,
            "model": f"VietOCR ({base_name})",
            "epochs_run": 0,
            "checkpoint": cached_pth,
            "val_metrics": val_m,
            "test_id_card_metrics": test_m,
            "isolated_mrz_43char_probe": mrz_probe,
        }
        (out_dir / "full_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"experiment": "pretrained", "val_overall": val_m["overall"], "test_overall": test_m.get("overall")}, indent=2))
        return

    # Build train pool strictly obeying source provenance & controlled VinText ratio
    all_tr = load_ocr_pairs([(data_root / "all_train_gt.txt", 0)], data_root, vocab, seed)
    vintext_tr = [x for x in all_tr if x[2] == "vintext_rec"]
    intl_tr = [x for x in all_tr if x[2] == "hc_rec_intl"]
    vn_real_tr = [x for x in all_tr if x[2] in {"cccd_rec", "gplx_rec", "bhyt_rec"}]

    rng = random.Random(seed)
    rng.shuffle(vintext_tr)
    if args.experiment == "mixed_non_pseudo":
        train_items = vintext_tr[: args.vintext_cap] + intl_tr
    else:  # domain_vn_id
        train_items = vn_real_tr + vintext_tr[: args.vintext_cap] + intl_tr

    if args.smoke:
        train_items = train_items[:256]
        val_eval_pool = val_id_items[:128]
        epochs = args.epochs if args.epochs is not None else 2
    else:
        val_eval_pool = val_id_items + vintext_val_only[:250]
        epochs = args.epochs if args.epochs is not None else (15 if args.experiment == "mixed_non_pseudo" else int(u_cfg.get("epochs", 25)))

    train_aug = OcrTrainAugmenter(seed=seed, enabled=bool(u_cfg.get("augment_train", True)))
    train_ds = OcrPairDataset(
        train_items, data_root, vocab,
        vcfg["dataset"]["image_height"], vcfg["dataset"]["image_min_width"], vcfg["dataset"]["image_max_width"],
        transform=train_aug,
    )

    lr = float(u_cfg.get("lr", 3e-4))
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=float(u_cfg.get("weight_decay", 0.01)))
    criterion = LabelSmoothingLoss(len(vocab), padding_idx=vocab.pad, smoothing=0.1)
    use_amp = bool(u_cfg.get("amp", True)) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_ep = 1
    best_cer = 1e9
    best_ep = 1
    history = []
    last_ckpt = out_dir / "last_state.pth"
    if args.resume and last_ckpt.exists():
        st = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        start_ep = st["epoch"] + 1
        best_cer = st.get("best_cer", 1e9)
        history = st.get("history", [])
        print(f"Resumed VietOCR {args.experiment} from epoch {start_ep}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    nan_inf_detected = False
    patience = 6 if not args.smoke else 99
    no_improve = 0
    t0 = time.perf_counter()

    ep = start_ep
    while ep <= epochs:
        try:
            train_loader = DataLoader(train_ds, batch_sampler=WidthBucketSampler(train_ds.cluster_indices, batch_size, True), collate_fn=collate_ocr_batch, num_workers=0)
            model.train()
            ep_loss = 0.0
            steps = 0
            for batch in train_loader:
                img = batch["img"].to(device, non_blocking=True)
                tgt_in = batch["tgt_input"].to(device, non_blocking=True)
                tgt_out = batch["tgt_output"].to(device, non_blocking=True)
                pad_mask = batch["tgt_padding_mask"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(img, tgt_in, tgt_key_padding_mask=pad_mask)
                    loss = criterion(out.view(-1, out.size(2)), tgt_out.view(-1))
                if not torch.isfinite(loss):
                    nan_inf_detected = True
                    raise ValueError(f"Non-finite VietOCR loss detected at epoch {ep}: {loss.item()}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                ep_loss += float(loss.item())
                steps += 1

            tr_loss = round(ep_loss / max(1, steps), 4)
            val_res = evaluate_ocr_items(model, vocab, val_eval_pool, data_root, vcfg, device, batch_size, max_dec)
            vo = val_res["overall"]
            rec = {"epoch": ep, "train_loss": tr_loss, **vo}
            history.append(rec)
            print(f"[{args.experiment}] Epoch {ep}/{epochs}: {rec}")

            if vo["cer"] < best_cer - 1e-4:
                best_cer = vo["cer"]
                best_ep = ep
                no_improve = 0
                torch.save(model.state_dict(), out_dir / "best.pth")
            else:
                no_improve += 1

            torch.save({"epoch": ep, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "best_cer": best_cer, "history": history}, last_ckpt)
            if no_improve >= patience:
                print(f"Early stopping VietOCR {args.experiment} at epoch {ep} (best_epoch={best_ep})")
                break
            ep += 1
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and batch_size > 2:
                batch_size = max(2, batch_size // 2)
                print(f"[OOM Recovery] Reducing VietOCR batch_size -> {batch_size}")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                raise

    train_sec = round(time.perf_counter() - t0, 2)
    best_pth = out_dir / "best.pth"
    if best_pth.exists():
        model.load_state_dict(torch.load(best_pth, map_location=device))

    val_full = evaluate_ocr_items(model, vocab, val_id_items + vintext_val_only, data_root, vcfg, device, batch_size, max_dec)
    test_full = evaluate_ocr_items(model, vocab, test_id_items, data_root, vcfg, device, batch_size, max_dec) if args.eval_test else {}
    mrz_probe = evaluate_ocr_items(model, vocab, mrz_43_all, data_root, vcfg, device, batch_size, max_dec) if args.eval_test else {}

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    model_size_mb = round(best_pth.stat().st_size / (1024 ** 2), 2) if best_pth.exists() else 0.0

    summary = {
        "task": "text_recognition",
        "experiment": args.experiment,
        "model": f"VietOCR ({base_name})",
        "smoke": args.smoke,
        "epochs_configured": epochs,
        "best_epoch": best_ep,
        "batch_size_actual": batch_size,
        "train_samples": len(train_ds),
        "val_samples": len(val_eval_pool),
        "nan_inf_detected": nan_inf_detected,
        "train_seconds": train_sec,
        "peak_vram_mb": peak_vram_mb,
        "model_size_mb": model_size_mb,
        "ram_used_gb": round(psutil.virtual_memory().used / (1024 ** 3), 2),
        "disk_free_gb": round(shutil.disk_usage(ROOT).free / (1024 ** 3), 2),
        "checkpoint": str(best_pth.relative_to(ROOT)).replace("\\", "/"),
        "val_metrics": val_full,
        "test_id_card_metrics": test_full,
        "isolated_mrz_43char_probe": mrz_probe,
        "history": history,
    }
    out_file = out_dir / ("smoke_summary.json" if args.smoke else "full_summary.json")
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "experiment": args.experiment,
        "best_epoch": best_ep,
        "train_seconds": train_sec,
        "val_overall": val_full["overall"],
        "test_overall": test_full.get("overall"),
    }, indent=2))


if __name__ == "__main__":
    main()
