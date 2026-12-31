
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import BertForSequenceClassification, BertTokenizerFast

from phase2.train_baseline import (
    ROOT,
    PairDataset,
    load_pairs,
    make_collator,
    metrics,
    norm,
)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probabilities = []
    labels = []

    for batch in loader:
        y = batch.pop("labels").cpu().numpy()
        batch = {
            key: value.to(device, non_blocking=True)
            for key, value in batch.items()
        }

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=amp,
        ):
            logits = model(**batch).logits

        probabilities.extend(
            torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
        )
        labels.extend(y.tolist())

    return (
        np.asarray(labels, dtype=np.int64),
        np.asarray(probabilities, dtype=np.float64),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="bert_qqp_laptop20k_v1")
    parser.add_argument("--epoch", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    checkpoint = (
        ROOT / "runs" / args.run
        / f"checkpoint-epoch-{args.epoch}" / "model"
    )
    output = (
        ROOT / "runs"
        / f"{args.run}_eval_epoch{args.epoch}"
    )

    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    if output.exists():
        raise FileExistsError(
            f"Evaluation output already exists: {output}"
        )

    if not 0 < args.threshold < 1:
        raise ValueError("Threshold must be between 0 and 1.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp

    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Inference batch size:", args.batch_size)

    tokenizer = BertTokenizerFast.from_pretrained(checkpoint)
    model = BertForSequenceClassification.from_pretrained(checkpoint)
    model.to(device)

    data_dir = ROOT / "data"

    evaluations = {
        "qqp_validation": load_pairs(
            data_dir / "qqp_validation.parquet",
            "question1",
            "question2",
        ),
        "paws_wiki_dev": load_pairs(
            data_dir / "paws_validation.parquet",
            "sentence1",
            "sentence2",
        ),
    }

    collator = make_collator(tokenizer, args.max_length)

    loaders = {
        name: DataLoader(
            PairDataset(frame),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collator,
            pin_memory=device.type == "cuda",
        )
        for name, frame in evaluations.items()
    }

    output.mkdir(parents=True, exist_ok=False)
    report = {
        "checkpoint": str(checkpoint),
        "epoch": args.epoch,
        "threshold": args.threshold,
        "max_length": args.max_length,
        "inference_batch_size": args.batch_size,
        "mixed_precision_fp16": amp,
        "evaluations": {},
    }

    start = time.time()

    for name, frame in evaluations.items():
        print(f"\nEvaluating {name} ({len(frame)} rows)...", flush=True)

        y, probabilities = predict(
            model, loaders[name], device, amp
        )

        result = metrics(y, probabilities, args.threshold)

        prediction_frame = frame.copy()
        prediction_frame["prob_paraphrase"] = probabilities
        prediction_frame["predicted_label"] = (
            probabilities >= args.threshold
        ).astype(np.int64)

        if name == "qqp_validation":
            original_run = ROOT / "runs" / args.run
            with open(
                original_run / "train_question_set.json",
                encoding="utf-8",
            ) as file:
                train_questions = set(json.load(file))

            a_seen = frame.text_a.map(
                lambda x: bool(norm(x) and norm(x) in train_questions)
            ).to_numpy()

            b_seen = frame.text_b.map(
                lambda x: bool(norm(x) and norm(x) in train_questions)
            ).to_numpy()

            counts = a_seen.astype(int) + b_seen.astype(int)

            groups = {}
            for count, group_name in {
                0: "neither_seen",
                1: "one_seen",
                2: "both_seen",
            }.items():
                mask = counts == count
                groups[group_name] = {
                    "questions_seen": count,
                    **metrics(
                        y[mask],
                        probabilities[mask],
                        args.threshold,
                    ),
                }

            result["question_overlap_groups"] = groups
            prediction_frame["question1_seen_in_train"] = a_seen
            prediction_frame["question2_seen_in_train"] = b_seen
            prediction_frame["seen_question_count"] = counts

        prediction_frame.to_csv(
            output / f"predictions_{name}.csv",
            index=False,
        )

        report["evaluations"][name] = result
        print(name, result, flush=True)

    report["evaluation_seconds"] = round(time.time() - start, 2)

    with open(output / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nEvaluation saved to:", output)


if __name__ == "__main__":
    main()
