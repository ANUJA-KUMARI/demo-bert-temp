# Phase 2 Status

## Completed

- Dataset availability and integrity checks for QQP and PAWS-Wiki.
- Dataset audits, including split overlap and duplicate-pair checks.
- BERT-base-uncased baseline trained on a seeded 20,000-row QQP training sample for two epochs.
- Epoch-level checkpoint/resume support added to the baseline trainer.
- Baseline evaluation on QQP validation and PAWS-Wiki validation.
- Diagnostics investigating the baseline's cross-dataset generalization gap.
- Training configuration, evaluation metrics, and baseline findings documented.

## Baseline run

Run: `runs/bert_qqp_laptop20k_v1`

- Model: `google-bert/bert-base-uncased`
- Training data: 20,000 sampled QQP training rows (seed 42)
- Epochs: 2
- Maximum sequence length: 128
- Batch size: 1; gradient accumulation: 16
- Learning rate: 2e-5
- Decision threshold: 0.5

## Evaluation snapshot

| Evaluation split | Accuracy | Paraphrase F1 |
|---|---:|---:|
| QQP validation (40,430 rows) | 0.8518 | 0.8069 |
| PAWS-Wiki validation (8,000 rows) | 0.4663 | 0.6046 |

On PAWS-Wiki validation, the model predicted the paraphrase class for 7,259 of 8,000 examples (90.74%). Its class-0 accuracy was approximately 10.45%, while class-1 accuracy was approximately 92.23%.

## Diagnostic interpretation

The sampled QQP training data showed different lexical-overlap distributions by label (mean Jaccard: 0.3068 for class 0 and 0.4727 for class 1). PAWS-Wiki validation had very high and nearly identical overlap for both labels (0.8925 for class 0 and 0.8940 for class 1). This is consistent with a substantial dataset/distribution shift and a possible lexical-overlap shortcut. It does not, by itself, prove the model's internal mechanism.

The PAWS validation pairs were longer on average than QQP validation pairs, but no PAWS validation pair exceeded the 128-token limit in the diagnostic; truncation is therefore unlikely to explain the observed failure.

## Incomplete / pending

- An exploratory QQP + PAWS mixed-training run was interrupted during epoch 1. It produced no completed epoch checkpoint and has no valid evaluation results. Do not report performance for it.
- Explanation-stability experiments with LIME and SHAP have not yet been completed.
- Final analysis and research report remain pending until explanation results are generated and checked.

**Important:** Do not describe Phase 2 as fully complete until the explanation-stability experiments and final analysis are complete. Do not use the untouched test splits for tuning.
