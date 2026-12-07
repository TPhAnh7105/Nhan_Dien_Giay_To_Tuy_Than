"""PhoBERT KIE/NER Trainer & Field-Mapping + Regex Baseline Comparator (Phase 5).

Supports 3 experiments cleanly:
- `real_only`: Train & evaluate PhoBERT strictly on real-style CCCD+GPLX KIE (4,000 samples)
- `real_plus_synthetic`: Train & evaluate PhoBERT on CCCD+GPLX+BHYT+HC_VN (6,300 samples),
  reporting separate metrics for `real` vs `synthetic` test slices
- `rule_regex`: Deterministic Field Mapping + Regex baseline for Vietnamese ID BIO NER

Tracks:
- Entity-level Precision, Recall, F1, per-entity F1, Field Exact Match
- Latency (ms/sample), Peak VRAM, RAM, Model Size, Best Epoch, NaN/Inf check
- Automatic CUDA OOM recovery & checkpoint resume support
"""

import argparse
import gc
import json
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.training.metrics import compute_bio_ner_metrics, extract_bio_spans


def encode_kie_sample(tokens: List[str], ner_tags: List[str], tokenizer: Any, label2id: Dict[str, int], max_length: int = 256) -> Dict[str, Any]:
    sub_ids, sub_labels, word_positions = [], [], []
    for w_idx, (word, tag) in enumerate(zip(tokens, ner_tags)):
        sub_toks = tokenizer.tokenize(word) or [tokenizer.unk_token]
        ids = tokenizer.convert_tokens_to_ids(sub_toks)
        if len(sub_ids) + len(ids) > max_length - 2:
            break
        seq_pos = len(sub_ids) + 1
        word_positions.append((w_idx, seq_pos))
        sub_ids.extend(ids)
        sub_labels.append(label2id[tag])
        sub_labels.extend([-100] * (len(ids) - 1))

    input_ids = [tokenizer.cls_token_id] + sub_ids + [tokenizer.sep_token_id]
    labels = [-100] + sub_labels + [-100]
    attn = [1] * len(input_ids)
    kept_tags = [ner_tags[w_idx] for w_idx, _ in word_positions]
    return {
        "input_ids": input_ids,
        "attention_mask": attn,
        "labels": labels,
        "word_positions": [p for _, p in word_positions],
        "kept_tags": kept_tags,
    }


class KieDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tokenizer: Any, label2id: Dict[str, int], max_length: int = 256) -> None:
        self.rows = rows
        self.samples = [
            encode_kie_sample(r["tokens"], r["ner_tags"], tokenizer, label2id, max_length)
            for r in rows
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {**self.samples[idx], "is_synthetic": bool(self.rows[idx].get("is_synthetic", False)), "doc_type": self.rows[idx].get("doc_type", "unknown"), "sample_id": self.rows[idx].get("sample_id", str(idx))}


def collate_kie(batch: List[Dict[str, Any]], pad_id: int) -> Dict[str, Any]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attn, labels, wpos, ktags, is_syn, dtypes, sids = [], [], [], [], [], [], [], []
    for x in batch:
        pad_n = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_id] * pad_n)
        attn.append(x["attention_mask"] + [0] * pad_n)
        labels.append(x["labels"] + [-100] * pad_n)
        wpos.append(x["word_positions"])
        ktags.append(x["kept_tags"])
        is_syn.append(x["is_synthetic"])
        dtypes.append(x["doc_type"])
        sids.append(x["sample_id"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "word_positions": wpos,
        "kept_tags": ktags,
        "is_synthetic": is_syn,
        "doc_types": dtypes,
        "sample_ids": sids,
    }


def compute_per_entity_f1(true_seqs: List[List[str]], pred_seqs: List[List[str]]) -> Dict[str, Dict[str, float]]:
    tp_c, fp_c, fn_c = defaultdict(int), defaultdict(int), defaultdict(int)
    for tr, pr in zip(true_seqs, pred_seqs):
        s_tr = set(extract_bio_spans(tr))
        s_pr = set(extract_bio_spans(pr))
        for e, a, b in s_tr & s_pr:
            tp_c[e] += 1
        for e, a, b in s_pr - s_tr:
            fp_c[e] += 1
        for e, a, b in s_tr - s_pr:
            fn_c[e] += 1
    out = {}
    for ent in sorted(set(tp_c) | set(fp_c) | set(fn_c)):
        tp, fp, fn = tp_c[ent], fp_c[ent], fn_c[ent]
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-9, p + r) if (p + r) > 0 else 0.0
        out[ent] = {"support": tp + fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
    return out


# ---------------------------------------------------------------------------
# Deterministic Rule + Regex Baseline for Vietnamese IDs
# ---------------------------------------------------------------------------
ANCHOR_MAP = [
    (["họ và tên", "ho va ten", "họ tên", "full name"], "full_name"),
    (["ngày sinh", "ngay sinh", "date of birth", "sinh ngày"], "date_of_birth"),
    (["giới tính", "gioi tinh", "sex"], "gender"),
    (["quốc tịch", "quoc tich", "nationality"], "nationality"),
    (["quê quán", "que quan", "place of origin", "nơi sinh"], "place_of_origin"),
    (["nơi thường trú", "noi thuong tru", "nơi cư trú", "noi cu tru", "địa chỉ", "address", "place of residence"], "place_of_residence"),
    (["có giá trị đến", "co gia tri den", "giá trị đến", "date of expiry", "expires"], "expiry_date"),
    (["ngày cấp", "ngay cap", "issue date", "cấp ngày"], "issue_date"),
    (["nơi cấp", "noi cap", "nơi đăng ký"], "issue_place"),
    (["kcb ban đầu", "đk kcb", "bệnh viện"], "initial_hospital"),
    (["từ ngày", "giá trị sử dụng"], "valid_from"),
    (["đủ 05 năm", "5 năm liên tục"], "five_years_date"),
    (["hạng", "class"], "license_class"),
    (["số", "mã số", "no"], "id_number"),
]

STOP_MARKERS = {
    "họ", "ngày", "giới", "quốc", "quê", "nơi", "địa", "có", "giá", "hạng", "bệnh", "từ", "đủ", "cơ", "đặc",
    "full", "date", "sex", "nationality", "place", "address", "class", "number", "no", "mã", "số",
}


def predict_rule_regex_bio(tokens: List[str]) -> List[str]:
    tags = ["O"] * len(tokens)
    n = len(tokens)
    i = 0
    while i < n:
        t = tokens[i]
        low = t.lower().strip(",.:;")
        # Direct strong regex patterns
        if re.fullmatch(r"(?:HS|DN|GD|TE|CN|HT|CH|NN|TK|SV|XK|HN|HC|DK|DT|BT|XD|GB|CC|CK|CB|KC|HD|QN|CA|CY|TN)\d{13}", t.upper()):
            tags[i] = "B-id_number"
            i += 1
            continue
        if re.fullmatch(r"\d{9}|\d{12}|[A-Z]\d{7}", t.upper()) and i > 0 and ("số" in tokens[i - 1].lower() or "no" in tokens[i - 1].lower() or ":" in tokens[i - 1]):
            tags[i] = "B-id_number"
            i += 1
            continue
        if re.fullmatch(r"[A-Z0-9<]{25,}", t):
            tags[i] = "B-mrz"
            i += 1
            continue
        if low in {"nam", "nữ", "nu"} and i > 0 and any(k in tokens[max(0, i - 3) : i] for k in ["tính", "tinh", "Sex", "sex", ":"]):
            tags[i] = "B-gender"
            i += 1
            continue

        # Context window anchor match (2-4 tokens before i)
        win3 = " ".join(tokens[i : min(n, i + 4)]).lower()
        matched_ent = None
        adv = 0
        for phrases, ent in ANCHOR_MAP:
            for ph in phrases:
                if win3.startswith(ph):
                    matched_ent = ent
                    adv = len(ph.split())
                    break
            if matched_ent:
                break
        if matched_ent and i + adv < n:
            j = i + adv
            while j < n and tokens[j] in {":", "/", "-", "."}:
                j += 1
            if j < n:
                span_end = j
                while span_end < min(n, j + 10):
                    w_low = tokens[span_end].lower().strip(",.:;")
                    if span_end > j and (w_low in STOP_MARKERS or tokens[span_end] in {"|", ";"}):
                        break
                    if matched_ent in {"date_of_birth", "expiry_date", "issue_date", "valid_from", "five_years_date", "id_number", "gender", "license_class"} and span_end > j:
                        break
                    tags[span_end] = f"B-{matched_ent}" if span_end == j else f"I-{matched_ent}"
                    span_end += 1
                i = span_end
                continue
        i += 1
    return tags


def eval_rule_baseline(rows: List[Dict[str, Any]], valid_entities: set) -> Dict[str, Any]:
    t0 = time.perf_counter()
    true_seqs, pred_seqs = [], []
    real_tr, real_pr, syn_tr, syn_pr = [], [], [], []
    for r in rows:
        tr = r["ner_tags"]
        pr = [
            tag if (tag == "O" or tag[2:] in valid_entities) else "O"
            for tag in predict_rule_regex_bio(r["tokens"])
        ]
        true_seqs.append(tr)
        pred_seqs.append(pr)
        if r.get("is_synthetic", False):
            syn_tr.append(tr)
            syn_pr.append(pr)
        else:
            real_tr.append(tr)
            real_pr.append(pr)
    lat = round(((time.perf_counter() - t0) * 1000.0) / max(1, len(rows)), 3)
    res = compute_bio_ner_metrics(true_seqs, pred_seqs)
    res["latency_ms_per_sample"] = lat
    res["per_entity"] = compute_per_entity_f1(true_seqs, pred_seqs)
    if real_tr:
        res["real_slice"] = compute_bio_ner_metrics(real_tr, real_pr)
    if syn_tr:
        res["synthetic_slice"] = compute_bio_ner_metrics(syn_tr, syn_pr)
    return res


def evaluate_kie_loader(model: Any, loader: DataLoader, id2label: Dict[int, str], device: torch.device) -> Dict[str, Any]:
    model.eval()
    tot_loss = 0.0
    steps = 0
    true_seqs, pred_seqs = [], []
    real_tr, real_pr, syn_tr, syn_pr = [], [], [], []
    dtype_tr, dtype_pr = defaultdict(list), defaultdict(list)
    failed = []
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
            tot_loss += float(out.loss.item())
            steps += 1
            pred_ids = out.logits.argmax(dim=-1).cpu().numpy()
            for i in range(len(batch["kept_tags"])):
                positions = batch["word_positions"][i]
                tr = batch["kept_tags"][i]
                pr = [id2label[int(pred_ids[i, pos])] for pos in positions]
                true_seqs.append(tr)
                pred_seqs.append(pr)
                dt = batch["doc_types"][i]
                dtype_tr[dt].append(tr)
                dtype_pr[dt].append(pr)
                if batch["is_synthetic"][i]:
                    syn_tr.append(tr)
                    syn_pr.append(pr)
                else:
                    real_tr.append(tr)
                    real_pr.append(pr)
                if set(extract_bio_spans(tr)) != set(extract_bio_spans(pr)):
                    failed.append({"sample_id": batch["sample_ids"][i], "doc_type": dt, "is_synthetic": batch["is_synthetic"][i]})
                n_items += 1

    m = compute_bio_ner_metrics(true_seqs, pred_seqs)
    m["val_loss"] = round(tot_loss / max(1, steps), 4)
    m["latency_ms_per_sample"] = round(inf_ms / max(1, n_items), 3)
    m["per_entity"] = compute_per_entity_f1(true_seqs, pred_seqs)
    m["per_doc_type"] = {dt: compute_bio_ner_metrics(dtype_tr[dt], dtype_pr[dt]) for dt in sorted(dtype_tr)}
    if real_tr:
        m["real_slice"] = compute_bio_ner_metrics(real_tr, real_pr)
    if syn_tr:
        m["synthetic_slice"] = compute_bio_ner_metrics(syn_tr, syn_pr)
    m["failed_count"] = len(failed)
    m["failed_samples_no_pii"] = failed[:25]
    return m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--experiment", choices=["real_only", "real_plus_synthetic", "rule_regex"], default="real_plus_synthetic")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    labels_meta = json.loads((ROOT / cfg["labels_path"]).read_text(encoding="utf-8"))
    label2id = labels_meta["label2id"]
    id2label = {int(k): v for k, v in labels_meta["id2label"].items()}
    valid_ents = {l[2:] for l in label2id if l.startswith("B-")}

    real_only = args.experiment == "real_only"
    tr_rows = [json.loads(l) for l in (ROOT / (cfg["real_only_train"] if real_only else cfg["train_file"])).read_text(encoding="utf-8").splitlines() if l.strip()]
    va_rows = [json.loads(l) for l in (ROOT / (cfg["real_only_val"] if real_only else cfg["val_file"])).read_text(encoding="utf-8").splitlines() if l.strip()]
    te_rows = [json.loads(l) for l in (ROOT / (cfg["real_only_test"] if real_only else cfg["test_file"])).read_text(encoding="utf-8").splitlines() if l.strip()]

    out_dir = ROOT / "runs" / "kie" / (args.experiment + ("_smoke" if args.smoke else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.experiment == "rule_regex":
        summary = {
            "task": "kie",
            "experiment": "rule_regex_baseline",
            "val_metrics": eval_rule_baseline(va_rows, valid_ents),
            "test_metrics": eval_rule_baseline(te_rows, valid_ents) if args.eval_test else {},
        }
        (out_dir / "full_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"experiment": "rule_regex", "val": {k: summary["val_metrics"][k] for k in ("precision", "recall", "f1", "exact_match", "latency_ms_per_sample")}, "test": {k: summary["test_metrics"][k] for k in ("precision", "recall", "f1", "exact_match", "latency_ms_per_sample")} if summary["test_metrics"] else None}, indent=2))
        return

    model_name = cfg["pretrained_model"]
    exp_ckpt = out_dir / "last_checkpoint"
    if args.resume and exp_ckpt.exists():
        tokenizer = AutoTokenizer.from_pretrained(exp_ckpt)
        model = AutoModelForTokenClassification.from_pretrained(exp_ckpt)
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=len(label2id), id2label=id2label, label2id=label2id, local_files_only=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=len(label2id), id2label=id2label, label2id=label2id)

    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    model.to(device)

    if args.smoke:
        tr_rows = tr_rows[:256]
        va_rows = va_rows[:128]
        epochs = args.epochs if args.epochs is not None else 2
    else:
        epochs = args.epochs if args.epochs is not None else int(cfg.get("epochs", 10))

    max_len = int(cfg.get("max_length", 256))
    batch_size = args.batch_size if args.batch_size is not None else int(cfg.get("batch_size", 8))
    grad_accum = int(cfg.get("grad_accum_steps", 2))

    train_ds = KieDataset(tr_rows, tokenizer, label2id, max_len)
    val_ds = KieDataset(va_rows, tokenizer, label2id, max_len)
    test_ds = KieDataset(te_rows, tokenizer, label2id, max_len) if args.eval_test else None

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    optimizer = AdamW(model.parameters(), lr=float(cfg.get("learning_rate", 3e-5)), weight_decay=float(cfg.get("weight_decay", 0.01)))
    total_steps = max(1, (max(1, len(train_ds) // batch_size) // grad_accum) * epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * float(cfg.get("warmup_ratio", 0.1))), total_steps)
    use_amp = bool(cfg.get("fp16", True)) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.perf_counter()
    best_f1 = -1.0
    best_ep = 1
    if args.resume and (out_dir / "best_checkpoint").exists():
        _bm = AutoModelForTokenClassification.from_pretrained(out_dir / "best_checkpoint").to(device)
        _vl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=lambda b: collate_kie(b, tokenizer.pad_token_id))
        best_f1 = evaluate_kie_loader(_bm, _vl, id2label, device)["f1"]
        del _bm
    nan_inf_detected = False
    history = []

    ep = 1
    while ep <= epochs:
        try:
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=lambda b: collate_kie(b, tokenizer.pad_token_id))
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=lambda b: collate_kie(b, tokenizer.pad_token_id))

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
                if not torch.isfinite(loss):
                    nan_inf_detected = True
                    raise ValueError(f"Non-finite PhoBERT loss at epoch {ep}")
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

            vm = evaluate_kie_loader(model, val_loader, id2label, device)
            rec = {"epoch": ep, "train_loss": round(ep_loss / max(1, steps), 4), **{k: vm[k] for k in ("val_loss", "precision", "recall", "f1", "exact_match", "latency_ms_per_sample")}}
            history.append(rec)
            print(f"[{args.experiment}] Epoch {ep}/{epochs}: {rec}")

            if vm["f1"] >= best_f1:
                best_f1 = vm["f1"]
                best_ep = ep
                model.save_pretrained(out_dir / "best_checkpoint")
                tokenizer.save_pretrained(out_dir / "best_checkpoint")
            model.save_pretrained(exp_ckpt)
            tokenizer.save_pretrained(exp_ckpt)
            ep += 1
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and batch_size > 2:
                batch_size = max(2, batch_size // 2)
                print(f"[OOM Recovery] Reducing PhoBERT batch_size -> {batch_size}")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                raise

    train_sec = round(time.perf_counter() - t0, 2)
    best_model = AutoModelForTokenClassification.from_pretrained(out_dir / "best_checkpoint").to(device)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=lambda b: collate_kie(b, tokenizer.pad_token_id))
    val_final = evaluate_kie_loader(best_model, val_loader, id2label, device)
    test_final = {}
    if test_ds is not None:
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=lambda b: collate_kie(b, tokenizer.pad_token_id))
        test_final = evaluate_kie_loader(best_model, test_loader, id2label, device)

    ckpt_dir = out_dir / "best_checkpoint"
    model_size_mb = round(sum(f.stat().st_size for f in ckpt_dir.glob("*") if f.is_file()) / (1024 ** 2), 2)
    summary = {
        "task": "kie",
        "experiment": args.experiment,
        "model": f"PhoBERT ({model_name})",
        "smoke": args.smoke,
        "epochs_configured": epochs,
        "best_epoch": best_ep,
        "batch_size_actual": batch_size,
        "grad_accum_steps": grad_accum,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds) if test_ds is not None else 0,
        "nan_inf_detected": nan_inf_detected,
        "train_seconds": train_sec,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0,
        "model_size_mb": model_size_mb,
        "ram_used_gb": round(psutil.virtual_memory().used / (1024 ** 3), 2),
        "disk_free_gb": round(shutil.disk_usage(ROOT).free / (1024 ** 3), 2),
        "checkpoint": str(ckpt_dir.relative_to(ROOT)).replace("\\", "/"),
        "val_metrics": val_final,
        "test_metrics": test_final,
        "history": history,
    }
    out_file = out_dir / ("smoke_summary.json" if args.smoke else "full_summary.json")
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"experiment": args.experiment, "best_epoch": best_ep, "train_seconds": train_sec, "val_f1": val_final["f1"], "test_f1": test_final.get("f1")}, indent=2))


if __name__ == "__main__":
    main()
