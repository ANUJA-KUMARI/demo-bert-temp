#!/usr/bin/env python3
"""Freeze a completed baseline checkpoint and inference settings."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir",type=Path)
    args=p.parse_args()
    root=args.run_dir.resolve()
    for name in ("run_config.json","metrics.json"):
        if not (root/name).is_file(): p.error(f"Missing {root/name}")
    model=root/"model"
    files=sorted(x for x in model.rglob("*") if x.is_file())
    if not files: p.error("No model checkpoint files found.")
    cfg=json.loads((root/"run_config.json").read_text(encoding="utf-8"))
    metrics=json.loads((root/"metrics.json").read_text(encoding="utf-8"))
    frozen={
        "status":"frozen","run":root.name,
        "model":cfg["model"],"model_revision":cfg["model_revision"],
        "seed":cfg["seed"],"training_split":cfg["training_split"],
        "training_rows":cfg["training_rows"],"epochs":cfg["epochs"],
        "learning_rate":cfg["learning_rate"],"batch_size":cfg["batch_size"],
        "gradient_accumulation":cfg["gradient_accumulation"],
        "effective_batch_size":cfg["effective_batch_size"],"max_length":cfg["max_length"],
        "padding":cfg["padding"],"truncation":cfg["truncation"],"pair_order":cfg["pair_order"],
        "decision_threshold":cfg["threshold"],"threshold_policy":cfg["threshold_policy"],
        "evaluation_splits":cfg["evaluation_splits"],
        "untouched_holdouts":cfg["untouched_holdouts"],
        "metrics":metrics["evaluations"],
        "checkpoint_sha256":{str(x.relative_to(root)):sha(x) for x in files},
    }
    output=root/"frozen_config.json"
    output.write_text(json.dumps(frozen,indent=2),encoding="utf-8")
    print("Wrote",output)
    print(json.dumps(frozen,indent=2))

if __name__=="__main__": main()
