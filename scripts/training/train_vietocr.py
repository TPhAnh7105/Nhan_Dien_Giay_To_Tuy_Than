"""Pure-PyTorch VietOCR Text Recognition Trainer & Smoke-Test Runner (Phase 4).

Avoids `vietocr.model.trainer` (`imgaug` dependency missing on Python 3.12) and
avoids duplicating images into LMDB by streaming directly from
`training_data/text_recognition/` with width bucketing, OOV character filtering,
train-only `OcrTrainAugmenter`, FP16 AMP on CUDA, and CER / WER / Exact Match /
latency evaluation.
"""

import argparse
import json
import os
import random
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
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
    if cand.exists():
        return str(cand)
    return ""


class OcrListDataset(Dataset):
    def __init__(
        self,
        gt_path: Path,
        data_root: Path,
        vocab: Any,
        image_height: int = 32,
        image_min_width: int = 32,
        image_max_width: int = 512,
        transform: Any = None,
        max_samples: int = 0,
        seed: int = 42,
    ) -> None:
        self.data_root = data_root
        self.vocab = vocab
        self.image_height = image_height
        self.image_min_width = image_min_width
        self.image_max_width = image_max_width
        self.transform = transform

        items: List[Tuple[str, str]] = []
        for ln in gt_path.read_text(encoding="utf-8").splitlines():
            if "\t" not in ln:
                continue
            rel, txt = ln.split("\t", 1)
            txt = unicodedata.normalize("NFC", txt.strip())
            # Filter to characters present in VietOCR vocabulary
            clean_txt = "".join(c for c in txt if c in vocab.c2i)
            if not clean_txt:
                continue
            p = data_root / rel
            if p.exists():
                items.append((rel, clean_txt))

        if max_samples > 0 and len(items) > max_samples:
            rng = random.Random(seed)
            rng.shuffle(items)
            items = items[:max_samples]

        self.samples = items
        self.cluster_indices: Dict[int, List[int]] = defaultdict(list)
        for i, (rel, _) in enumerate(self.samples):
            with Image.open(self.data_root / rel) as im:
                w, h = im.size
            nw, _ = resize(w, h, self.image_height, self.image_min_width, self.image_max_width)
            self.cluster_indices[nw].append(i)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rel, txt = self.samples[idx]
        with Image.open(self.data_root / rel) as im:
            rgb = im.convert("RGB")
            if self.transform is not None:
                rgb = self.transform(rgb)
            arr = process_image(rgb, self.image_height, self.image_min_width, self.image_max_width)
        word = self.vocab.encode(txt)
        return {"img": arr, "word": word, "text": txt, "rel": rel}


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


def collate_ocr_batch(batch: List[Dict[str, Any]], masked_lm: bool = False) -> Dict[str, Any]:
    max_len = max(len(x["word"]) for x in batch)
    imgs, tgt_inputs, masks, texts, rels = [], [], [], [], []
    for x in batch:
        imgs.append(x["img"])
        w = x["word"]
        l = len(w)
        tgt = np.concatenate([w, np.zeros(max_len - l, dtype=np.int64)])
        tgt_inputs.append(tgt)
        one_len = max(0, l - 1)
        tw = np.concatenate([np.ones(one_len, dtype=np.float32), np.zeros(max_len - one_len, dtype=np.float32)])
        masks.append(tw == 0)
        texts.append(x["text"])
        rels.append(x["rel"])

    tgt_input_t = np.array(tgt_inputs, dtype=np.int64).T  # T x B
    tgt_output = np.roll(tgt_input_t, -1, axis=0).T       # B x T
    tgt_output[:, -1] = 0
    if masked_lm:
        m = (np.random.random(tgt_input_t.shape) < 0.05) & (tgt_input_t > 2)
        tgt_input_t[m] = 3

    return {
        "img": torch.tensor(np.array(imgs, dtype=np.float32)),
        "tgt_input": torch.tensor(tgt_input_t, dtype=torch.long),
        "tgt_output": torch.tensor(tgt_output, dtype=torch.long),
        "tgt_padding_mask": torch.tensor(np.array(masks), dtype=torch.bool),
        "texts": texts,
        "rels": rels,
    }


def evaluate_ocr(model: Any, vocab: Any, loader: DataLoader, device: torch.device, max_decode_len: int) -> Tuple[float, Dict[str, Any]]:
    model.eval()
    criterion = LabelSmoothingLoss(len(vocab), padding_idx=vocab.pad, smoothing=0.1)
    total_loss = 0.0
    n_batches = 0
    preds: List[str] = []
    refs: List[str] = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_inf = 0.0
    with torch.no_grad():
        for batch in loader:
            img = batch["img"].to(device, non_blocking=True)
            tgt_in = batch["tgt_input"].to(device, non_blocking=True)
            tgt_out = batch["tgt_output"].to(device, non_blocking=True)
            pad_mask = batch["tgt_padding_mask"].to(device, non_blocking=True)

            out = model(img, tgt_in, tgt_key_padding_mask=pad_mask)
            loss = criterion(out.view(-1, out.size(2)), tgt_out.view(-1))
            total_loss += float(loss.item())
            n_batches += 1

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = time.perf_counter()
            decoded_ids, _ = translate(img, model, max_seq_length=max_decode_len)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_inf += (time.perf_counter() - ts) * 1000.0
            preds.extend(vocab.batch_decode(decoded_ids.tolist()))
            refs.extend(batch["texts"])

    metrics = compute_ocr_metrics(preds, refs)
    metrics["val_loss"] = round(total_loss / max(1, n_batches), 4)
    metrics["latency_ms_per_img"] = round(t_inf / max(1, len(refs)), 3)
    return metrics["val_loss"], metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-val", type=int, default=0)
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

    model, vocab = build_model(vcfg)
    cached_pth = find_cached_vietocr_weights(base_name)
    if cached_pth:
        sd = torch.load(cached_pth, map_location=device)
        model.load_state_dict(sd, strict=False)
        print(f"Loaded pretrained VietOCR weights from {cached_pth}")

    epochs = args.epochs if args.epochs is not None else (2 if args.smoke else int(u_cfg.get("epochs", 30)))
    batch_size = args.batch_size if args.batch_size is not None else int(u_cfg.get("batch_size", 16))
    max_tr = args.max_train if args.max_train > 0 else (256 if args.smoke else 0)
    max_va = args.max_val if args.max_val > 0 else (128 if args.smoke else 0)

    data_root = ROOT / "training_data" / "text_recognition"
    train_aug = OcrTrainAugmenter(seed=seed, enabled=bool(u_cfg.get("augment_train", True)))
    train_ds = OcrListDataset(ROOT / u_cfg["train_gt"], data_root, vocab, vcfg["dataset"]["image_height"], vcfg["dataset"]["image_min_width"], vcfg["dataset"]["image_max_width"], transform=train_aug, max_samples=max_tr, seed=seed)
    val_ds = OcrListDataset(ROOT / u_cfg["val_gt"], data_root, vocab, vcfg["dataset"]["image_height"], vcfg["dataset"]["image_min_width"], vcfg["dataset"]["image_max_width"], transform=None, max_samples=max_va, seed=seed)

    train_loader = DataLoader(train_ds, batch_sampler=WidthBucketSampler(train_ds.cluster_indices, batch_size, True), collate_fn=lambda b: collate_ocr_batch(b, False), num_workers=0)
    val_loader = DataLoader(val_ds, batch_sampler=WidthBucketSampler(val_ds.cluster_indices, batch_size, False), collate_fn=lambda b: collate_ocr_batch(b, False), num_workers=0)

    out_dir = ROOT / (u_cfg["output_dir"] + ("_smoke" if args.smoke else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    optimizer = AdamW(model.parameters(), lr=float(u_cfg.get("lr", 3e-4)), weight_decay=float(u_cfg.get("weight_decay", 0.01)))
    criterion = LabelSmoothingLoss(len(vocab), padding_idx=vocab.pad, smoothing=0.1)
    use_amp = bool(u_cfg.get("amp", True)) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.perf_counter()
    best_cer = 1e9
    history = []
    for ep in range(1, epochs + 1):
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
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            ep_loss += float(loss.item())
            steps += 1

        tr_loss = round(ep_loss / max(1, steps), 4)
        _, val_m = evaluate_ocr(model, vocab, val_loader, device, int(u_cfg.get("max_decode_len", 128)))
        rec = {"epoch": ep, "train_loss": tr_loss, **val_m}
        history.append(rec)
        print(f"Epoch {ep}/{epochs}: {rec}")
        if val_m["cer"] <= best_cer:
            best_cer = val_m["cer"]
            torch.save(model.state_dict(), out_dir / "best.pth")

    summary = {
        "task": "text_recognition",
        "model": f"VietOCR ({base_name})",
        "smoke": args.smoke,
        "epochs": epochs,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "pretrained_loaded": bool(cached_pth),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "checkpoint": str((out_dir / "best.pth").relative_to(ROOT)).replace("\\", "/"),
        "final_metrics": history[-1] if history else {},
        "history": history,
    }
    (out_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
