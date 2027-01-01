#!/usr/bin/env python3
"""Audit pinned QQP and PAWS-Wiki Parquet splits without modifying them."""
from __future__ import annotations
import argparse, json, re, unicodedata
from collections import Counter
from itertools import combinations
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DEFAULT_OUT = ROOT / "runs" / "phase2" / "data_audit"

def norm(value):
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKC", str(value)).lower()
    return re.sub(r"\s+", " ", value).strip()

def read(name, a, b):
    path = DATA / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run python data/download.py")
    available = pq.read_schema(path).names
    columns = [a, b, "label"] + (["idx"] if "idx" in available else [])
    return pq.read_table(path, columns=columns).to_pandas()

def label_counts(df):
    return {str(k): int(v) for k, v in df["label"].value_counts(dropna=False).sort_index().items()}

def keys(df, a, b, unordered=False):
    result = []
    for x, y in zip(df[a], df[b]):
        x, y = norm(x), norm(y)
        result.append(tuple(sorted((x, y))) if unordered else (x, y))
    return result

def pair_overlap(left, right, a, b, unordered=False):
    return len(set(keys(left, a, b, unordered)) & set(keys(right, a, b, unordered)))

def duplicates(df, a, b):
    ordered = keys(df, a, b, unordered=False)
    unordered = keys(df, a, b, unordered=True)

    def summarize(pair_keys):
        counts = Counter(pair_keys)
        labels = {}
        for key, label in zip(pair_keys, df["label"]):
            if pd.notna(label):
                labels.setdefault(key, set()).add(int(label))
        return {
            "duplicate_rows_beyond_first": int(sum(n - 1 for n in counts.values() if n > 1)),
            "duplicate_pair_groups": int(sum(n > 1 for n in counts.values())),
            "conflicting_label_groups": int(sum(len(v) > 1 for v in labels.values())),
            "conflicting_label_rows": int(sum(counts[k] for k, v in labels.items() if len(v) > 1)),
        }

    return {
        "ordered_exact_pairs": summarize(ordered),
        "unordered_pairs_including_reversed": summarize(unordered),
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    qt = read("qqp_train.parquet", "question1", "question2")
    qv = read("qqp_validation.parquet", "question1", "question2")
    pt = read("paws_train.parquet", "sentence1", "sentence2")
    pv = read("paws_validation.parquet", "sentence1", "sentence2")
    pe = read("paws_test.parquet", "sentence1", "sentence2")

    train_questions = {norm(q) for c in ("question1", "question2") for q in qt[c] if norm(q)}
    validation_questions = {norm(q) for c in ("question1", "question2") for q in qv[c] if norm(q)}
    group_counts = Counter()
    group_rows = []
    for row in qv.itertuples(index=False):
        a, b = norm(row.question1), norm(row.question2)
        seen_a, seen_b = bool(a and a in train_questions), bool(b and b in train_questions)
        group = "both_seen" if seen_a and seen_b else "one_seen" if seen_a or seen_b else "neither_seen"
        group_counts[group] += 1
        group_rows.append({
            "idx": getattr(row, "idx", ""),
            "question1_seen_in_train": seen_a,
            "question2_seen_in_train": seen_b,
            "seen_question_count": int(seen_a) + int(seen_b),
            "overlap_group": group,
            "label": int(row.label),
        })
    pd.DataFrame(group_rows).to_csv(args.out / "qqp_validation_overlap_groups.csv", index=False)

    qqp_overlap = {
        "ordered_exact_pair_overlap": pair_overlap(qt, qv, "question1", "question2"),
        "unordered_pair_overlap_including_reversed": pair_overlap(qt, qv, "question1", "question2", True),
    }
    paws = {"train": pt, "validation": pv, "test": pe}
    paws_overlap = {}
    for left, right in combinations(paws, 2):
        paws_overlap[f"{left}_vs_{right}"] = {
            "ordered_exact_pair_overlap": pair_overlap(paws[left], paws[right], "sentence1", "sentence2"),
            "unordered_pair_overlap_including_reversed": pair_overlap(paws[left], paws[right], "sentence1", "sentence2", True),
        }
    report = {
        "normalization": "Unicode NFKC, lowercase, trim, collapse whitespace; punctuation retained.",
        "qqp": {
            "train": {"rows": len(qt), "missing_question1": int(qt.question1.isna().sum()),
                      "missing_question2": int(qt.question2.isna().sum()), "labels": label_counts(qt),
                      "unique_questions": len(train_questions)},
            "validation": {"rows": len(qv), "missing_question1": int(qv.question1.isna().sum()),
                           "missing_question2": int(qv.question2.isna().sum()), "labels": label_counts(qv),
                           "unique_questions": len(validation_questions),
                           "rows_by_train_question_overlap_group": dict(group_counts)},
            "train_validation_pair_overlap": qqp_overlap,
            "overlap_group_rows_csv": "qqp_validation_overlap_groups.csv",
            "policy": "Preserve official train/validation rows; question reuse across distinct pairs is reported, not removed.",
        },
        "paws_wiki": {
            split: {"rows": len(frame), "missing_sentence1": int(frame.sentence1.isna().sum()),
                    "missing_sentence2": int(frame.sentence2.isna().sum()), "labels": label_counts(frame),
                    "duplicates": duplicates(frame, "sentence1", "sentence2")}
            for split, frame in paws.items()
        },
        "paws_wiki_cross_split_pair_overlap": paws_overlap,
        "holdout_policy": "PAWS-Wiki test is untouched during training and threshold/model selection. QQP test labels are hidden.",
        "paws_qqp": "Unavailable: official index archive access denied; PAWS-Wiki is the documented adversarial corpus.",
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote audit outputs to {args.out}")

if __name__ == "__main__":
    main()
