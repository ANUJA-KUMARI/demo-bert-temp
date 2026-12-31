# Explanation-Stability Experiment Methodology

## 1. Objective

Measure whether feature-attribution explanations remain stable when an input sentence pair is transformed into a meaning-preserving paraphrase, while separately tracking whether the model prediction remains unchanged.

The experiment is not intended to improve classification accuracy. It studies explanation consistency under controlled linguistic variation.

## 2. Frozen model

Use the already-trained baseline checkpoint from:

`runs/bert_qqp_laptop20k_v1/checkpoint-epoch-2`

Before running experiments, verify the actual saved model/tokenizer directory and freeze its configuration and file hashes. Do not substitute the untrained base BERT directory or the interrupted mixed-training run.

## 3. Perturbation conditions

For each selected original sentence pair, create and validate:

1. **Vocabulary perturbation:** lexical substitutions such as suitable synonyms, while retaining meaning.
2. **Structural perturbation:** syntactic restructuring, word-order changes, or grammatical reformulation while retaining meaning.
3. **Combined perturbation:** vocabulary and structural changes applied together.

Keep the original and transformed examples paired by a stable example identifier. Record the perturbation type and transformation metadata. Exclude transformations that alter the intended label or meaning.

## 4. Explanation methods

Generate explanations for the original and transformed inputs using both:

- LIME
- SHAP

Use the same frozen model, prediction interface, class target, and preprocessing for all conditions. Record package versions, random seeds, explainer settings, and any sampling/background configuration so the runs are reproducible.

## 5. Attribution alignment

Token-level explanations need a consistent feature space before similarity is calculated:

- Aggregate subword-token attributions to word-level features.
- Preserve the sentence segment identity (sentence A versus sentence B).
- Align features over the union of words/features in the original and transformed inputs.
- Assign zero attribution to an aligned feature absent from one input, and document the alignment rule.
- Document how repeated words are aggregated.
- Keep the attribution sign; do not compare only absolute values unless that is a separately declared analysis.

## 6. Stability metric

For aligned attribution vectors (a) and (b), calculate cosine similarity:

`cos(a,b) = (a · b) / (||a|| ||b||)`

If either vector has zero norm, mark cosine similarity as undefined rather than silently assigning a value.

Report similarity separately for vocabulary, structural, and combined perturbations, and separately for LIME and SHAP. Summarize distributions (for example, mean, median, and spread), not only a single aggregate.

## 7. Prediction consistency

Record the original and transformed model predictions and their predicted probabilities. Report prediction consistency separately from explanation similarity. A stable prediction does not imply a stable explanation.

## 8. Data separation and validity

- Use validation data for experiment development and analysis.
- Keep QQP test and PAWS-Wiki test splits untouched; do not tune perturbation rules, thresholds, or explainer settings on them.
- Include a semantic/label-preservation check for every generated perturbation.
- Record exclusions and failed generations.
- Avoid claims that lexical overlap is the model's proven internal decision mechanism; current diagnostics support a hypothesis, not proof.

## 9. Required outputs

Save a row-level results table containing example ID, source split, perturbation type, original/transformed text identifiers, original/transformed predictions, prediction consistency, explainer name, aligned cosine similarity, undefined-metric flag, and relevant explainer settings.

Also save:
- frozen model/configuration metadata and checkpoint hashes;
- perturbation-generation metadata and validation outcomes;
- aggregate tables and plots;
- package/environment versions;
- a limitations note covering dataset shift, perturbation validity, and explainer approximation/sampling effects.
