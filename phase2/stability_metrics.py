"""Shared attribution alignment and stability metrics for Phase 2.

Attributions are supplied as (segment, feature, score) triples. Repeated
features are summed within each sentence segment. Missing aligned features
receive zero. Signed scores are retained.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from typing import Iterable

import numpy as np


def normalize_feature(feature: str) -> str:
    value = unicodedata.normalize("NFKC", str(feature)).casefold().strip()
    return re.sub(r"\s+", " ", value)


def aligned_vectors(
    original: Iterable[tuple[str, str, float]],
    transformed: Iterable[tuple[str, str, float]],
) -> tuple[list[tuple[str, str]], np.ndarray, np.ndarray]:
    """Align two attribution lists on (segment, normalized feature).

    Repeated occurrences are summed, and absent features are zero-filled.
    Segment identity prevents a word in sentence A matching the same word
    in sentence B.
    """
    def aggregate(rows):
        values = defaultdict(float)
        for segment, feature, score in rows:
            key = (str(segment), normalize_feature(feature))
            if not key[1]:
                continue
            number = float(score)
            if not math.isfinite(number):
                raise ValueError(f"Non-finite attribution for {key}: {score}")
            values[key] += number
        return values

    left = aggregate(original)
    right = aggregate(transformed)
    keys = sorted(set(left) | set(right))
    a = np.asarray([left.get(key, 0.0) for key in keys], dtype=np.float64)
    b = np.asarray([right.get(key, 0.0) for key in keys], dtype=np.float64)
    return keys, a, b


def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float | None:
    """Return signed cosine similarity, or None for a zero/invalid norm."""
    x = np.asarray(list(a), dtype=np.float64)
    y = np.asarray(list(b), dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("Attribution vectors must have identical shapes")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Attribution vectors must contain only finite values")
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    if nx == 0.0 or ny == 0.0:
        return None
    return float(np.dot(x, y) / (nx * ny))


def prediction_consistent(original_label: int, transformed_label: int) -> bool:
    return int(original_label) == int(transformed_label)


def summarize(values: Iterable[float | None]) -> dict:
    """Summarize defined similarities and count undefined comparisons."""
    values = list(values)
    defined = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(defined):
        return {"n_total": len(values), "n_defined": 0,
                "n_undefined": len(values), "mean": None,
                "median": None, "std": None}
    return {
        "n_total": len(values),
        "n_defined": int(len(defined)),
        "n_undefined": int(len(values) - len(defined)),
        "mean": float(np.mean(defined)),
        "median": float(np.median(defined)),
        "std": float(np.std(defined, ddof=0)),
    }
