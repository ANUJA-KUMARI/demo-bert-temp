# Phase 2: Explanation Stability Across Paraphrases

## Abstract

[Write after completing the explanation-stability experiments. State the objective, methods, datasets, main measured findings, and limitations.]

## 1. Introduction

Explain why prediction consistency and explanation consistency are distinct properties for NLP systems. State the research question and scope.

## 2. Research objectives

- Evaluate explanation stability under meaning-preserving lexical perturbations.
- Evaluate explanation stability under meaning-preserving structural perturbations.
- Evaluate explanation stability under combined perturbations.
- Compare LIME and SHAP.
- Analyze explanation similarity separately from prediction consistency.

## 3. Datasets and model

Describe QQP and PAWS-Wiki, the audited splits, the BERT-base-uncased baseline, and the exact frozen checkpoint. Include training configuration and reproducibility metadata.

## 4. Baseline results

Report the existing validation results:

| Split | Accuracy | Paraphrase F1 |
|---|---:|---:|
| QQP validation | 0.8518 | 0.8069 |
| PAWS-Wiki validation | 0.4663 | 0.6046 |

Discuss the PAWS-Wiki generalization gap and the lexical-overlap diagnostic carefully. The evidence is consistent with dataset shift / a possible lexical-overlap shortcut, but does not establish the model's internal mechanism.

## 5. Perturbation methodology

Describe vocabulary, structural, and combined transformations; semantic/label-preservation validation; and exclusion criteria.

## 6. Explanation methods and alignment

Describe LIME and SHAP settings, token-to-word aggregation, sentence-segment identity, feature alignment, treatment of absent/repeated features, and cosine similarity.

## 7. Explanation-stability results

[Insert completed results tables, plots, sample-level analyses, and prediction-consistency results. Do not invent values.]

## 8. Discussion

Compare perturbation conditions and explainers. Discuss cases where predictions remain unchanged but explanations vary. Distinguish observations from hypotheses.

## 9. Limitations

Discuss dataset shift, model training scope, perturbation quality, attribution alignment choices, explainer stochasticity/approximation, and the fact that test splits were held out.

## 10. Conclusion and future work

Summarize only supported findings and propose carefully scoped next steps.

## Reproducibility statement

List repository commit, frozen checkpoint hash, data manifest, software versions, seeds, and commands needed to reproduce the experiments.
