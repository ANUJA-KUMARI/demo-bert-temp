# Explanation-Stability Results

> Template only. Do not fill in or claim results until the experiment has actually been run.

## Run metadata

- Frozen checkpoint:
- Checkpoint hash:
- Dataset split:
- Number of original examples:
- LIME version/settings:
- SHAP version/settings:
- Random seed:
- Perturbation generator/version:

## Example counts

| Condition | Generated | Semantically validated | Excluded |
|---|---:|---:|---:|
| Vocabulary | | | |
| Structural | | | |
| Combined | | | |

## Prediction consistency

| Perturbation | Prediction consistency |
|---|---:|
| Vocabulary | |
| Structural | |
| Combined | |

## Explanation similarity

| Explainer | Perturbation | N valid pairs | Mean cosine | Median cosine | Std. dev. |
|---|---|---:|---:|---:|---:|
| LIME | Vocabulary | | | | |
| LIME | Structural | | | | |
| LIME | Combined | | | | |
| SHAP | Vocabulary | | | | |
| SHAP | Structural | | | | |
| SHAP | Combined | | | | |

## Interpretation

- Which perturbation condition has the lowest explanation similarity?
- Does prediction consistency remain high when explanation similarity decreases?
- Are the LIME and SHAP patterns similar or different?
- Are there examples with unchanged predictions but substantially changed attributions?
- What limitations arise from alignment, explainer approximation, or perturbation validity?

## Reproducibility and caveats

Record all exclusions, undefined cosine values, seeds, package versions, model hashes, and explainer settings. Do not infer causality from descriptive comparisons alone.
