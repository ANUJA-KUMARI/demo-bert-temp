# Phase 2 — Datasets and model preparation

All commands run from the repository root. Raw QQP question text, downloaded models, and run outputs stay local; do not commit them.

## 2.1 Pin datasets and record sizes, labels, and splits

The canonical data are the pinned Parquet sources in `data/manifest.json`.

| Dataset | Split | Rows | Class 0 | Class 1 |
|---|---|---:|---:|---:|
| GLUE QQP | Train | 363,846 | 229,468 | 134,378 |
| GLUE QQP | Validation | 40,430 | 25,545 | 14,885 |
| GLUE QQP | Test | 390,965 | hidden (-1) | hidden (-1) |
| PAWS-Wiki labeled final | Train | 49,401 | 27,572 | 21,829 |
| PAWS-Wiki labeled final | Validation | 8,000 | 4,461 | 3,539 |
| PAWS-Wiki labeled final | Test | 8,000 | 4,464 | 3,536 |

QQP test labels are hidden and are not used for evaluation. PAWS-QQP remains unavailable because its official index archive returned AccessDenied. PAWS-Wiki is the adversarial corpus in this workflow; the Wikipedia-versus-Quora domain difference is a limitation to report.

Download and verify all pinned Parquet files:

```bash
python data/download.py
python data/download.py --check
```

The downloader verifies byte counts and SHA-256 digests against the committed manifest. Install the Phase 2-only dependencies after installing the CUDA-enabled PyTorch build for your machine:

```bash
python -m pip install -r requirements-phase2.txt
```

Do not install the general `requirements.txt` over a working CUDA PyTorch environment; its Torch pin is intended for the separate CPU pilot reproduction.

## 2.2 Deduplication, leakage, and split policy

Run:

```bash
python -m phase2.audit_data
```

Outputs are written to `runs/phase2/data_audit/`:
- `report.json`: row counts, labels, missing values, duplicates/conflicting PAWS labels, QQP pair overlap and PAWS cross-split pair overlap.
- `qqp_validation_overlap_groups.csv`: each QQP validation pair grouped by whether neither, one, or both questions occur in the actual QQP training split.

Normalization is Unicode NFKC, lowercase, trim, and collapse whitespace; punctuation is retained. Repeated questions across different QQP pairs are measured, not automatically removed. Official train/validation partitions are preserved. PAWS conflicting-label rows are audited; do not silently alter source Parquet files. PAWS-Wiki test is held out from training, model selection, and threshold tuning.

## 2.3 Preprocessing contract

The baseline uses the pinned `google-bert/bert-base-uncased` model and its matching `BertTokenizerFast` files:
- Pair order is always A then B: `[CLS] A [SEP] B [SEP]`.
- No manual text lowercasing or punctuation stripping; the uncased tokenizer handles case normalization.
- Maximum total pair length: 128 WordPieces.
- Longest-first truncation; right-side truncation; dynamic padding to the longest item in each batch.
- Label 0 = not paraphrase; label 1 = paraphrase.
- The same tokenizer, pair order, maximum length, truncation, and padding are used at inference.
- Initial decision threshold is predeclared at 0.50.

## 2.4 Train the fixed-seed BERT baseline

Fetch the pinned BERT-base weights:

```bash
python fetch.py --model base
```

For a first feasibility run on a 4 GB laptop GPU:

```bash
python -m phase2.train_baseline --run bert_qqp_laptop40k --limit 40000 --batch-size 1 --grad-accum 16 --epochs 2 --seed 42
```

For the full QQP training split on a machine with sufficient memory and time:

```bash
python -m phase2.train_baseline --run bert_qqp_full_seed42 --limit 0 --batch-size 8 --grad-accum 2 --epochs 2 --seed 42
```

Training uses AdamW, linear learning-rate decay with 6% warmup, gradient clipping, FP16 autocast when CUDA is available, and gradient checkpointing. It evaluates only on QQP validation and PAWS-Wiki validation. The PAWS-Wiki test split remains untouched. Per-example validation probabilities and metrics are saved.

The QQP validation report includes three subgroups based on questions seen in the actual training sample: neither question seen, exactly one seen, or both seen. This allows the validation overlap to be interpreted rather than hidden by one aggregate score.

## 2.5 Freeze checkpoint and inference settings

After a successful run:

```bash
python -m phase2.freeze_run runs/bert_qqp_laptop40k
```

This produces `frozen_config.json` with model revision, seed, data size, optimizer and training settings, tokenizer/inference settings, threshold, validation metrics, and SHA-256 hashes for all checkpoint files. Treat the frozen checkpoint and configuration as immutable for later phases. Different seeds/configurations are distinct runs and need separate freeze records.

## Scope boundary

No paraphrase generation, robustness experiments, explanation attribution, or paper claims are part of Phase 2. PAWS-QQP remains a documented unavailable dataset; its absence does not block the PAWS-Wiki-based baseline.
