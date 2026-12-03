"""PhoBERT BIO NER / KIE Experimental Trainer & Smoke-Test Runner (Phase 4).

Manually aligns word-level BIO tags to `PhobertTokenizer` slow BPE subwords
(`is_fast=False`), trains `vinai/phobert-base` with FP16 AMP on CUDA, evaluates
strict entity-level Precision / Recall / F1, Exact Match, and inference latency
(ms/sample), and saves best checkpoint + JSON summary.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.training.metrics import compute_bio_ner_metrics


def encode_kie_sample(
    tokens: List[str],
    ner_tags: List[str],
    tokenizer: Any,
    label2id: Dict[str, int],
    max_length: int = 256,
) -> Dict[str, Any]:
    sub_ids: List[int] = []
    sub_labels: List[int] = []
    word_positions: List[Tuple[int, int]] = []  # (orig_word_idx, seq_pos)

    for w_idx, (word, tag) in enumerate(zip(tokens, ner_tags)):
        sub_toks = tokenizer.tokenize(word)
        if not sub_toks:
            sub_toks = [tokenizer.unk_token]
        ids = tokenizer.convert_tokens_to_ids(sub_toks)
        if len(sub_ids) + len(ids) > max_length - 2:
            break
        seq_pos = len(sub_ids) + 1  # +1 for <s>
        word_positions.append((w_idx, seq_pos))
        sub_ids.extend(ids)
        sub_labels.append(label2id[tag])
        sub_labels.extend([-100] * (len(ids) - 1))

    input_ids = [tokenizer.cls_token_id] + sub_ids + [tokenizer.sep_token_id]
    labels = [-100] + sub_labels + [-100]
    attn = [1] * len(input_ids)
    # Truncated original tags matching word_positions
    kept_tags = [ner_tags[w_idx] for w_idx, _ in word_positions]

    return {
        "input_ids": input_ids,
        "attention_mask": attn,
        "labels": labels,
        "word_positions": [pos for _, pos in word_positions],
        "kept_tags": kept_tags,
    }


class KieDataset(Dataset):
    def __init__(
        self,
        jsonl_path: Path,
        tokenizer: Any,
        label2id: Dict[str, int],
        max_length: int = 256,
        max_samples: int = 0,
        seed: int = 42,
    ) -> None:
        rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if max_samples > 0 and len(rows) > max_samples:
            rng = random.Random(seed)
            rng.shuffle(rows)
            rows = rows[:max_samples]
        self.samples = [
            encode_kie_sample(r["tokens"], r["ner_tags"], tokenizer, label2id, max_length)
            for r in rows
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def collate_kie(batch: List[Dict[str, Any]], pad_id: int) -> Dict[str, Any]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attn, labels, wpos, ktags = [], [], [], [], []
    for x in batch:
        pad_n = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_id] * pad_n)
        attn.append(x["attention_mask"] + [0] * pad_n)
        labels.append(x["labels"] + [-100] * pad_n)
        wpos.append(x["word_positions"])
        ktags.append(x["kept_tags"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "word_positions": wpos,
        "kept_tags": ktags,
    }


def evaluate_kie(
    model: Any,
    loader: DataLoader,
    id2label: Dict[int, str],
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    steps = 0
    true_seqs: List[List[str]] = []
    pred_seqs: List[List[str]] = []
    inf_ms = 0.0
    n_items = 0

    with torch.no_grad():
        for batch in loader:
            inp = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            lbl = batch["labels"].to(device, non_blocking=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = time.perf_counter()
            out = model(input_ids=inp, attention_mask=mask, labels=lbl)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            inf_ms += (time.perf_counter() - ts) * 1000.0
            total_loss += float(out.loss.item())
            steps += 1
            pred_ids = out.logits.argmax(dim=-1).cpu().numpy()
            for i in range(len(batch["kept_tags"])):
                positions = batch["word_positions"][i]
                p_tags = [id2label[int(pred_ids[i, pos])] for pos in positions]
                pred_seqs.append(p_tags)
                true_seqs.append(batch["kept_tags"][i])
                n_items += 1

    m = compute_bio_ner_metrics(true_seqs, pred_seqs)
    m["val_loss"] = round(total_loss / max(1, steps), 4)
    m["latency_ms_per_sample"] = round(inf_ms / max(1, n_items), 3)
    return m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--real-only", action="store_true", help="Train/eval only on real-style CCCD+GPLX subset")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-val", type=int, default=0)
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    labels_meta = json.loads((ROOT / cfg["labels_path"]).read_text(encoding="utf-8"))
    label2id = labels_meta["label2id"]
    id2label = {int(k): v for k, v in labels_meta["id2label"].items()}

    model_name = cfg["pretrained_model"]
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            num_labels=len(label2id),
            id2label=id2label,
            label2id=label2id,
            local_files_only=True,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            num_labels=len(label2id),
            id2label=id2label,
            label2id=label2id,
        )

    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    model.to(device)

    tr_path = ROOT / (cfg["real_only_train"] if args.real_only else cfg["train_file"])
    va_path = ROOT / (cfg["real_only_val"] if args.real_only else cfg["val_file"])

    epochs = args.epochs if args.epochs is not None else (2 if args.smoke else int(cfg.get("epochs", 10)))
    batch_size = args.batch_size if args.batch_size is not None else int(cfg.get("batch_size", 8))
    max_tr = args.max_train if args.max_train > 0 else (256 if args.smoke else 0)
    max_va = args.max_val if args.max_val > 0 else (128 if args.smoke else 0)
    max_len = int(cfg.get("max_length", 256))

    train_ds = KieDataset(tr_path, tokenizer, label2id, max_len, max_samples=max_tr, seed=seed)
    val_ds = KieDataset(va_path, tokenizer, label2id, max_len, max_samples=max_va, seed=seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=lambda b: collate_kie(b, tokenizer.pad_token_id))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=lambda b: collate_kie(b, tokenizer.pad_token_id))

    out_dir = ROOT / (cfg["output_dir"] + ("_smoke" if args.smoke else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    grad_accum = int(cfg.get("grad_accum_steps", 2))
    total_steps = max(1, (len(train_loader) // grad_accum) * epochs)
    optimizer = AdamW(model.parameters(), lr=float(cfg.get("learning_rate", 3e-5)), weight_decay=float(cfg.get("weight_decay", 0.01)))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * float(cfg.get("warmup_ratio", 0.1))), total_steps)
    use_amp = bool(cfg.get("fp16", True)) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.perf_counter()
    best_f1 = -1.0
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader):
            inp = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            lbl = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(input_ids=inp, attention_mask=mask, labels=lbl)
                loss = out.loss / grad_accum
            scaler.scale(loss).backward()
            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            ep_loss += float(out.loss.item())
            steps += 1

        val_m = evaluate_kie(model, val_loader, id2label, device)
        rec = {"epoch": ep, "train_loss": round(ep_loss / max(1, steps), 4), **val_m}
        history.append(rec)
        print(f"Epoch {ep}/{epochs}: {rec}")
        if val_m["f1"] >= best_f1:
            best_f1 = val_m["f1"]
            model.save_pretrained(out_dir / "best_checkpoint")
            tokenizer.save_pretrained(out_dir / "best_checkpoint")

    summary = {
        "task": "kie",
        "model": f"PhoBERT ({model_name})",
        "smoke": args.smoke,
        "real_only": args.real_only,
        "epochs": epochs,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "checkpoint": str((out_dir / "best_checkpoint").relative_to(ROOT)).replace("\\", "/"),
        "final_metrics": history[-1] if history else {},
        "history": history,
    }
    (out_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
