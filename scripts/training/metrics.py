"""Evaluation metrics library for Phase 4 baseline & smoke tests (NhanDienGiayTo).

Implements:
- OCR metrics: CER, WER, Exact Match (exact DP Levenshtein, no external dependency)
- Corner metrics: PCK@0.05, PCK@0.10 (normalized by bbox diagonal or image diagonal)
- Classification metrics: Accuracy, macro Precision, macro Recall, macro F1
- BIO NER metrics: strict entity-span Precision, Recall, F1, Exact Match
- Latency benchmarking helper (CUDA-synchronized ms/sample)
"""

import time
from collections import Counter
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch


def edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    n, m = len(a), len(b)
    if n < m:
        return edit_distance(b, a)
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            ins = curr[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[m]


def compute_ocr_metrics(preds: List[str], refs: List[str]) -> Dict[str, float]:
    assert len(preds) == len(refs), "preds and refs length mismatch"
    if not refs:
        return {"samples": 0, "cer": 0.0, "wer": 0.0, "exact_match": 0.0}
    char_errs = 0
    char_tot = 0
    word_errs = 0
    word_tot = 0
    exact = 0
    for p, r in zip(preds, refs):
        p_s, r_s = p.strip(), r.strip()
        if p_s == r_s:
            exact += 1
        char_errs += edit_distance(p_s, r_s)
        char_tot += max(1, len(r_s))
        pw, rw = p_s.split(), r_s.split()
        word_errs += edit_distance(pw, rw)
        word_tot += max(1, len(rw))
    return {
        "samples": len(refs),
        "cer": round(char_errs / max(1, char_tot), 4),
        "wer": round(word_errs / max(1, word_tot), 4),
        "exact_match": round(exact / len(refs), 4),
    }


def compute_pck(
    pred_kpts: np.ndarray,
    gt_kpts: np.ndarray,
    gt_bboxes_xywh: np.ndarray,
    img_sizes_wh: Sequence[Tuple[int, int]] = (),
    alphas: Tuple[float, ...] = (0.05, 0.10),
) -> Dict[str, float]:
    """Compute PCK@alpha (normalized by GT bbox diagonal), corner order validity, and perspective warp validity.
    pred_kpts, gt_kpts: shape (N, 4, 2) in normalized [0,1] coords [TL, TR, BR, BL]
    gt_bboxes_xywh: shape (N, 4) -> (xc, yc, w, h) in normalized [0,1] coords
    """
    import cv2

    n = len(gt_kpts)
    if n == 0:
        return {
            "samples": 0,
            **{f"pck_{a:.2f}": 0.0 for a in alphas},
            "mean_norm_err": 0.0,
            "order_valid_rate": 0.0,
            "perspective_warp_valid_rate": 0.0,
        }
    diags = np.sqrt(np.maximum(gt_bboxes_xywh[:, 2], 1e-6) ** 2 + np.maximum(gt_bboxes_xywh[:, 3], 1e-6) ** 2)
    dists = np.linalg.norm(pred_kpts - gt_kpts, axis=-1)  # (N, 4)
    norm_dists = dists / diags[:, None]

    order_ok = 0
    warp_ok = 0
    for i in range(n):
        pk = pred_kpts[i]
        tl, tr, br, bl = pk
        if tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1] and tr[1] < br[1]:
            order_ok += 1
        iw, ih = img_sizes_wh[i] if i < len(img_sizes_wh) else (640, 640)
        pts_px = (pk * np.array([iw, ih], dtype=np.float64)).astype(np.float32)
        edges = np.roll(pts_px, -1, axis=0) - pts_px
        crosses = [edges[j, 0] * edges[(j + 1) % 4, 1] - edges[j, 1] * edges[(j + 1) % 4, 0] for j in range(4)]
        convex = all(c > 0 for c in crosses) or all(c < 0 for c in crosses)
        w_t = float(np.linalg.norm(pts_px[1] - pts_px[0]))
        w_b = float(np.linalg.norm(pts_px[2] - pts_px[3]))
        h_l = float(np.linalg.norm(pts_px[3] - pts_px[0]))
        h_r = float(np.linalg.norm(pts_px[2] - pts_px[1]))
        if convex and min(w_t, w_b, h_l, h_r) >= 8.0:
            dw, dh = max(w_t, w_b), max(h_l, h_r)
            dst = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(pts_px, dst)
            if abs(float(np.linalg.det(M[:2, :2]))) > 1e-4:
                warp_ok += 1

    out: Dict[str, float] = {
        "samples": int(n),
        "mean_norm_err": round(float(norm_dists.mean()), 4),
        "order_valid_rate": round(order_ok / n, 4),
        "perspective_warp_valid_rate": round(warp_ok / n, 4),
    }
    for a in alphas:
        out[f"pck_{a:.2f}"] = round(float((norm_dists <= a).mean()), 4)
    return out


def compute_classification_metrics(y_true: List[int], y_pred: List[int], num_classes: int, class_names: Sequence[str] = ()) -> Dict[str, Any]:
    if not y_true:
        return {"samples": 0, "accuracy": 0.0, "precision_macro": 0.0, "recall_macro": 0.0, "f1_macro": 0.0}
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    acc = float((yt == yp).mean())
    precs, recs, f1s = [], [], []
    per_class: Dict[str, Dict[str, float]] = {}
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    for c in range(num_classes):
        tp = int(((yt == c) & (yp == c)).sum())
        fp = int(((yt != c) & (yp == c)).sum())
        fn = int(((yt == c) & (yp != c)).sum())
        cname = class_names[c] if c < len(class_names) else str(c)
        if tp + fp + fn == 0:
            continue
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-9, p + r) if (p + r) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f1)
        per_class[cname] = {"support": tp + fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
    return {
        "samples": len(y_true),
        "accuracy": round(acc, 4),
        "precision_macro": round(float(np.mean(precs)) if precs else 0.0, 4),
        "recall_macro": round(float(np.mean(recs)) if recs else 0.0, 4),
        "f1_macro": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def extract_bio_spans(tags: List[str]) -> List[Tuple[str, int, int]]:
    spans = []
    cur_ent = None
    start = -1
    for i, t in enumerate(tags):
        if t.startswith("B-"):
            if cur_ent is not None:
                spans.append((cur_ent, start, i - 1))
            cur_ent = t[2:]
            start = i
        elif t.startswith("I-"):
            ent = t[2:]
            if cur_ent != ent:
                if cur_ent is not None:
                    spans.append((cur_ent, start, i - 1))
                cur_ent = ent
                start = i
        else:
            if cur_ent is not None:
                spans.append((cur_ent, start, i - 1))
                cur_ent = None
    if cur_ent is not None:
        spans.append((cur_ent, start, len(tags) - 1))
    return spans


def compute_bio_ner_metrics(true_seqs: List[List[str]], pred_seqs: List[List[str]]) -> Dict[str, float]:
    if not true_seqs:
        return {"samples": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "exact_match": 0.0}
    tp = fp = fn = 0
    exact = 0
    for tr, pr in zip(true_seqs, pred_seqs):
        s_tr = set(extract_bio_spans(tr))
        s_pr = set(extract_bio_spans(pr))
        if s_tr == s_pr:
            exact += 1
        tp += len(s_tr & s_pr)
        fp += len(s_pr - s_tr)
        fn += len(s_tr - s_pr)
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-9, p + r) if (p + r) > 0 else 0.0
    return {
        "samples": len(true_seqs),
        "true_entities": tp + fn,
        "pred_entities": tp + fp,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "exact_match": round(exact / len(true_seqs), 4),
    }


def benchmark_latency_ms(fn: Callable[[], Any], n_items: int, warmup: int = 2) -> float:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0
    return round(dt / max(1, n_items), 3)
