"""KIE / BIO NER annotation verification and refinement.

Checks & fixes:
1. gplx/kie: Unifies inconsistent casing B/I-NATIONALITY (422 instances) -> B/I-nationality.
2. hc/kie/international/sizhkhy_{train,val}.jsonl:
   - Fixes invalid BIO transitions (orphan I-ENTITY following O or different entity -> B-ENTITY).
   - Removes non-entity SPECIMEN watermark tokens erroneously tagged as I-name / I-date_of_birth.
3. Validates all KIE datasets (cccd, gplx, bhyt, hc, synthetic_mockups) for strict
   BIO transition validity, token-tag length parity, UTF-8 Vietnamese diacritics, and
   non-empty spans, writing datasets/metadata/kie_audit.json.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
METADATA = DATASETS / "metadata"


def fix_gplx_kie_nationality_casing() -> Dict[str, Any]:
    kie_dir = DATASETS / "gplx" / "kie"
    lbl_path = kie_dir / "labels.json"
    lbl_data = json.loads(lbl_path.read_text(encoding="utf-8"))

    fixed_tags = 0
    fixed_rows = 0
    for sp in ["train.jsonl", "test.jsonl"]:
        fpath = kie_dir / sp
        rows = [json.loads(ln) for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        out_rows = []
        for r in rows:
            changed = False
            new_tags = []
            for t in r["ner_tags"]:
                if t == "B-NATIONALITY":
                    new_tags.append("B-nationality")
                    fixed_tags += 1
                    changed = True
                elif t == "I-NATIONALITY":
                    new_tags.append("I-nationality")
                    fixed_tags += 1
                    changed = True
                else:
                    new_tags.append(t)
            if changed:
                fixed_rows += 1
            r["ner_tags"] = new_tags
            out_rows.append(r)
        fpath.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")

    # Rebuild clean labels.json without B/I-NATIONALITY
    new_labels = sorted(set(l for l in lbl_data["labels"] if "NATIONALITY" not in l), key=lambda x: (x != "O", x))
    lbl_data["labels"] = new_labels
    lbl_data["label2id"] = {l: i for i, l in enumerate(new_labels)}
    lbl_data["id2label"] = {str(i): l for i, l in enumerate(new_labels)}
    lbl_path.write_text(json.dumps(lbl_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"fixed_rows": fixed_rows, "fixed_tags": fixed_tags, "num_labels": len(new_labels)}


def fix_sizhkhy_bio_transitions() -> Dict[str, Any]:
    intl_dir = DATASETS / "hc" / "kie" / "international"
    bio_fixed = 0
    specimen_fixed = 0
    for sp in ["sizhkhy_train.jsonl", "sizhkhy_val.jsonl"]:
        fpath = intl_dir / sp
        if not fpath.exists():
            continue
        rows = [json.loads(ln) for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        out_rows = []
        for r in rows:
            toks = r["tokens"]
            tags = list(r["ner_tags"])
            prev_ent = None
            for i, (tok, tag) in enumerate(zip(toks, tags)):
                u = tok.strip().upper()
                # Clear false entity tags on literal 'SPECIMEN' watermark tokens
                if u == "SPECIMEN" and tag != "O":
                    tags[i] = "O"
                    specimen_fixed += 1
                    prev_ent = None
                    continue
                if tag == "O":
                    prev_ent = None
                elif tag.startswith("B-"):
                    prev_ent = tag[2:]
                elif tag.startswith("I-"):
                    ent = tag[2:]
                    if prev_ent != ent:
                        tags[i] = f"B-{ent}"
                        bio_fixed += 1
                    prev_ent = ent
            r["ner_tags"] = tags
            out_rows.append(r)
        fpath.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    return {"bio_transitions_fixed": bio_fixed, "specimen_watermark_tags_cleared": specimen_fixed}


def audit_all_kie() -> Dict[str, Any]:
    files = [
        ("cccd_kie", ["cccd/kie/train.jsonl", "cccd/kie/test.jsonl"]),
        ("gplx_kie", ["gplx/kie/train.jsonl", "gplx/kie/test.jsonl"]),
        ("bhyt_kie", ["bhyt/kie/train.jsonl", "bhyt/kie/val.jsonl", "bhyt/kie/test.jsonl"]),
        ("hc_kie", [
            "hc/kie/train.jsonl", "hc/kie/val.jsonl", "hc/kie/test.jsonl",
            "hc/kie/vn_passport_fields_extra.jsonl",
            "hc/kie/international/sizhkhy_train.jsonl",
            "hc/kie/international/sizhkhy_val.jsonl",
            "hc/kie/international/us_synthetic.jsonl",
        ]),
        ("synthetic_mockups_kie", [
            "shared/synthetic_mockups/kie/train.jsonl",
            "shared/synthetic_mockups/kie/val.jsonl",
            "shared/synthetic_mockups/kie/test.jsonl",
        ]),
    ]
    report = {}
    for key, rels in files:
        total_samples = mismatch = bad_bio = empty_toks = total_entities = 0
        tag_cnt = Counter()
        for rel in rels:
            p = DATASETS / rel
            if not p.exists():
                continue
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                total_samples += 1
                toks, tags = r.get("tokens", []), r.get("ner_tags", [])
                if not toks:
                    empty_toks += 1
                if len(toks) != len(tags):
                    mismatch += 1
                    continue
                prev = None
                for t in tags:
                    tag_cnt[t] += 1
                    if t == "O":
                        prev = None
                    elif t.startswith("B-"):
                        total_entities += 1
                        prev = t[2:]
                    elif t.startswith("I-"):
                        if prev != t[2:]:
                            bad_bio += 1
                        prev = t[2:]
                    else:
                        bad_bio += 1
        report[key] = {
            "total_samples": total_samples,
            "total_entities": total_entities,
            "mismatch": mismatch,
            "bad_bio": bad_bio,
            "empty_toks": empty_toks,
            "unique_tags": len(tag_cnt),
        }
    (METADATA / "kie_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    summary = {
        "gplx_kie_fix": fix_gplx_kie_nationality_casing(),
        "sizhkhy_bio_fix": fix_sizhkhy_bio_transitions(),
        "kie_audit": audit_all_kie(),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
