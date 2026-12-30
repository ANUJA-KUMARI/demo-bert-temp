# Phase 2 quick start

See [PHASE2.md](PHASE2.md) for the full protocol.

```bash
python data/download.py
python data/download.py --check
python -m phase2.audit_data
python fetch.py --model base
python -m phase2.train_baseline --run bert_qqp_laptop40k --limit 40000 --batch-size 1 --grad-accum 16 --epochs 2 --seed 42
python -m phase2.freeze_run runs/bert_qqp_laptop40k
```

Keep QQP text, downloaded weights, and training outputs local; do not commit them.
