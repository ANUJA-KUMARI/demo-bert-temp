# BERT Baseline Evaluation — QQP 20K Run

**Run:** `bert_qqp_laptop20k_v1`  
**Checkpoint:** Epoch 2  
**Branch:** `phase2-completion`  
**Training data:** 20,000 sampled examples from GLUE QQP train  
**Seed:** 42  
**Model:** BERT-base-uncased, 2 epochs  
**Maximum sequence length:** 128  
**Decision threshold:** 0.5  
**Evaluation batch size:** 4  
**Evaluation precision:** CUDA FP16 autocast enabled on NVIDIA GeForce RTX 3050 4GB Laptop GPU

> This report records the initial baseline evaluation. It does not claim that explanation instability causes classification errors. The purpose is to preserve classification behaviour before explanation-stability experiments.

## 1. Training summary

| Epoch | Mean training loss |
|---|---:|
| 1 | 0.431714 |
| 2 | 0.252428 |

Training loss decreased over the two epochs. This is a training-set observation and does not, by itself, establish generalisation.

## 2. Validation performance

| Dataset | Examples | Accuracy | Paraphrase F1 |
|---|---:|---:|---:|
| QQP validation | 40,430 | 0.851768 | 0.806933 |
| PAWS-Wiki validation (dev) | 8,000 | 0.466250 | 0.604556 |

The model performs substantially better on QQP validation than on PAWS-Wiki dev. This indicates a cross-dataset performance gap for this QQP-trained baseline.

## 3. QQP question-overlap analysis

Question overlap is defined using Unicode NFKC normalisation, lowercasing, trimming, and collapsing whitespace; punctuation is retained. Groups are based on whether zero, one, or both validation questions appear in the sampled training question set.

| Group | Examples | Accuracy | Paraphrase F1 |
|---|---:|---:|---:|
| Neither question seen | 33,756 | 0.848708 | 0.768148 |
| One question seen | 5,258 | 0.846710 | 0.873944 |
| Both questions seen | 1,416 | 0.943503 | 0.969466 |

Performance is highest when both questions have appeared in the training question set. This is an observed association and should be described as a question-reuse/overlap effect, not automatically as data leakage.

## 4. PAWS-Wiki confusion matrix

Rows are actual labels and columns are predicted labels. Class 1 denotes paraphrase; class 0 denotes non-paraphrase.

| Actual \\ Predicted | 0 (non-paraphrase) | 1 (paraphrase) |
|---|---:|---:|
| 0 (non-paraphrase) | 466 (TN) | 3,995 (FP) |
| 1 (paraphrase) | 275 (FN) | 3,264 (TP) |

### Prediction distribution

| Predicted class | Count | Percentage |
|---|---:|---:|
| 0 (non-paraphrase) | 741 | 9.26% |
| 1 (paraphrase) | 7,259 | 90.74% |

### Interpretation

- The model predicts the paraphrase class for 90.74% of PAWS-Wiki dev examples.
- It correctly identifies 466 of 4,461 actual non-paraphrase examples; 3,995 are false positives.
- It correctly identifies 3,264 of 3,539 actual paraphrase examples; 275 are false negatives.
- The false-positive rate for the non-paraphrase class is approximately 89.55% (3,995 / 4,461).
- The results show a strong tendency to predict paraphrase on PAWS-Wiki dev and poor recognition of non-paraphrase pairs at the predeclared 0.5 threshold.

This is evidence of a cross-dataset generalisation problem for this baseline. It is not evidence that explanation instability causes the classification errors.

## 5. Experimental safeguards and limitations

- Evaluation used QQP validation and PAWS-Wiki validation (dev).
- PAWS-Wiki test was not used.
- QQP test labels were not used.
- The threshold remained at 0.5; it was not tuned on PAWS-Wiki test.
- This is a 20,000-example training subset and a single seed/run, not a full-data or multi-seed result.
- The reported metrics are baseline classification results. Explanation stability has not yet been measured in this evaluation.
- The PAWS-Wiki dev results should be investigated further, including error examples and class-wise behaviour, before making broader claims.

## 6. Saved artifacts

Local evaluation output directory:

`runs/bert_qqp_laptop20k_v1_eval_epoch2/`

Expected files:
- `metrics.json`
- `predictions_qqp_validation.csv`
- `predictions_paws_wiki_dev.csv`

Training checkpoints are retained separately under:

`runs/bert_qqp_laptop20k_v1/checkpoint-epoch-1/`  
`runs/bert_qqp_laptop20k_v1/checkpoint-epoch-2/`

These run artifacts are local and may be excluded from Git by repository ignore rules. This Markdown report is the separately versioned summary.

## 7. Next research steps

1. Preserve this BERT result as the initial classification baseline.
2. Inspect representative PAWS-Wiki false positives and false negatives.
3. Establish a comparable DistilBERT baseline using the same data split, sample limit, seed, and evaluation protocol.
4. Proceed to explanation generation (LIME/SHAP) and quantify explanation stability across controlled paraphrase/perturbation types.
5. Keep classification performance analysis separate from explanation-stability claims.
