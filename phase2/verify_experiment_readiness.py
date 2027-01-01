#!/usr/bin/env python3
"""Read-only preflight for the Phase 2 explanation-stability experiments.

This script does not train, modify, or upload anything. It checks the local
baseline artifacts, dataset files, optional explainer packages, and runtime.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_file(path: Path, minimum_bytes: int = 1) -> tuple[bool, str]:
    if not path.is_file():
        return False, "MISSING"
    size = path.stat().st_size
    if size < minimum_bytes:
        return False, f"EMPTY/TOO SMALL ({size} bytes)"
    return True, f"OK ({size:,} bytes)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="bert_qqp_laptop20k_v1")
    parser.add_argument("--epoch", type=int, default=2)
    args = parser.parse_args()

    run_dir = ROOT / "runs" / args.run
    checkpoint = run_dir / f"checkpoint-epoch-{args.epoch}" / "model"
    required = [
        ("run configuration", run_dir / "run_config.json"),
        ("final run metrics", run_dir / "metrics.json"),
        ("checkpoint model config", checkpoint / "config.json"),
        ("checkpoint model weights", checkpoint / "model.safetensors"),
        ("checkpoint tokenizer", checkpoint / "tokenizer.json"),
        ("QQP validation", ROOT / "data" / "qqp_validation.parquet"),
        ("PAWS-Wiki validation", ROOT / "data" / "paws_validation.parquet"),
    ]

    print("PHASE 2 EXPLANATION-EXPERIMENT PREFLIGHT")
    print("=" * 48)
    print("Repository root:", ROOT)
    print("Run:", args.run)
    print("Epoch:", args.epoch)
    print("\nArtifact checks:")
    failed = []
    for label, path in required:
        ok, status = check_file(path)
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {status}")
        if not ok:
            failed.append(label)

    print("\nRuntime:")
    print("  Python:", platform.python_version())
    print("  PyTorch:", torch.__version__)
    print("  CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("  GPU:", torch.cuda.get_device_name(0))
        print("  GPU memory GiB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))

    print("\nExplainer packages:")
    for module, dist in (("lime", "lime"), ("shap", "shap")):
        available = importlib.util.find_spec(module) is not None
        print(f"  {module}: {'INSTALLED' if available else 'NOT INSTALLED'}"
              + (f" ({package_version(dist)})" if available else ""))

    if not failed:
        print("\nArtifact preflight: PASS")
        print("The local files needed for the planned validation-split experiments are present.")
        print("This does not validate model quality or explanation correctness.")
        return 0

    print("\nArtifact preflight: BLOCKED")
    print("Missing items:", ", ".join(failed))
    print("Do not start LIME/SHAP experiments until the missing local artifacts are restored.")
    print("No training was started and no files were changed.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
