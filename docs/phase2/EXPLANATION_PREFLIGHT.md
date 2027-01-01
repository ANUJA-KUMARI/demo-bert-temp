# Explanation Experiment Preflight

Run this read-only check before installing explainers or generating explanations:

```powershell
D:\ML-Environment\bert-phase2\Scripts\python.exe -m phase2.verify_experiment_readiness
```

Optional arguments:

```powershell
D:\ML-Environment\bert-phase2\Scripts\python.exe -m phase2.verify_experiment_readiness --run bert_qqp_laptop20k_v1 --epoch 2
```

The preflight checks the local run configuration, final metrics, selected epoch model/tokenizer, QQP validation and PAWS-Wiki validation files, Python/PyTorch/CUDA, and whether LIME and SHAP are installed.

It is deliberately read-only. It does not train a model, modify datasets, change thresholds, or touch either test split. A missing artifact is reported as a blocker; it is not silently downloaded or replaced.

## Important repository limitation

GitHub contains the run metadata and checkpoint information, but not the actual trained model weights or the full QQP parquet files. Those files must be present in the local working copy before the experiment can run. The script checks the local files rather than assuming that a GitHub directory entry means the model is available.
