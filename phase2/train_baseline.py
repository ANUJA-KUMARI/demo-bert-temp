#!/usr/bin/env python3
"""Train a reproducible BERT-base QQP baseline; reserve PAWS-Wiki test untouched."""
from __future__ import annotations
import argparse, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertForSequenceClassification, BertTokenizerFast, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]

class PairDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)
    def __len__(self):
        return len(self.frame)
    def __getitem__(self, index):
        row = self.frame.iloc[index]
        return {"a": str(row.text_a), "b": str(row.text_b), "label": int(row.label)}

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def load_pairs(path, a, b):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run python data/download.py")
    available = pq.read_schema(path).names
    id_column = "idx" if "idx" in available else "id" if "id" in available else None
    columns = [a, b, "label"] + ([id_column] if id_column else [])
    frame = pq.read_table(path, columns=columns).to_pandas()
    frame = frame.dropna(subset=[a, b, "label"]).copy()
    result = pd.DataFrame({"text_a": frame[a].astype(str), "text_b": frame[b].astype(str), "label": frame.label.astype(int)})
    if id_column:
        result["source_id"] = frame[id_column].to_numpy()
    return result

def make_collator(tokenizer, max_len):
    def collate(rows):
        encoded = tokenizer([x["a"] for x in rows], [x["b"] for x in rows],
                            truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        encoded["labels"] = torch.tensor([x["label"] for x in rows], dtype=torch.long)
        return encoded
    return collate

def metrics(y, p, threshold):
    pred = (p >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
    return {"n": int(len(y)), "accuracy": float((pred == y).mean()) if len(y) else None,
            "f1_paraphrase": float(2 * precision * recall / max(precision + recall, 1e-12)),
            "threshold": float(threshold)}

@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval(); probs=[]; labels=[]
    for batch in loader:
        y = batch.pop("labels").cpu().numpy()
        batch = {k:v.to(device, non_blocking=True) for k,v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(**batch).logits
        probs.extend(torch.softmax(logits.float(), dim=-1)[:,1].cpu().tolist()); labels.extend(y.tolist())
    return np.asarray(labels, dtype=np.int64), np.asarray(probs, dtype=np.float64)

def norm(s):
    import re, unicodedata
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s)).lower()).strip()

def group_metrics(frame, y, p, train_questions, threshold):
    a_seen = frame.text_a.map(lambda x: bool(norm(x) and norm(x) in train_questions)).to_numpy()
    b_seen = frame.text_b.map(lambda x: bool(norm(x) and norm(x) in train_questions)).to_numpy()
    counts = a_seen.astype(int) + b_seen.astype(int)
    names = {0:"neither_seen", 1:"one_seen", 2:"both_seen"}
    result = {}
    for count, name in names.items():
        mask = counts == count
        result[name] = {"questions_seen": count, **metrics(y[mask], p[mask], threshold)}
    return result, a_seen, b_seen, counts

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="bert_qqp_seed42")
    p.add_argument("--model-dir", type=Path, default=ROOT/"data"/"base")
    p.add_argument("--data-dir", type=Path, default=ROOT/"data")
    p.add_argument("--limit", type=int, default=0, help="0=all QQP train; set 40000 for laptop smoke test")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--resume", action="store_true", help="resume from the latest completed epoch checkpoint in this run directory")
    args = p.parse_args()
    out = ROOT/"runs"/args.run
    if out.exists() and not args.resume: p.error(f"{out} already exists; use --resume to continue this run or choose a new --run name.")
    if args.resume and not out.is_dir(): p.error(f"Cannot resume: run directory does not exist: {out}")
    if not 0 < args.threshold < 1: p.error("--threshold must be between 0 and 1.")
    if args.limit < 0 or args.batch_size < 1 or args.grad_accum < 1 or args.epochs < 1:
        p.error("--limit must be >= 0; batch-size, grad-accum, and epochs must be positive.")
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), "VRAM GiB:",
              round(torch.cuda.get_device_properties(0).total_memory/1024**3,2))
    print("Device:", device, "AMP:", amp)

    for filename in ("config.json", "model.safetensors", "vocab.txt"):
        if not (args.model_dir/filename).is_file():
            p.error(f"Missing {args.model_dir/filename}; run python fetch.py --model base.")
    train = load_pairs(args.data_dir/"qqp_train.parquet", "question1", "question2")
    if args.limit:
        train = train.sample(n=min(args.limit,len(train)), random_state=args.seed).reset_index(drop=True)
    if train.empty: p.error("No usable training rows.")
    train_questions = {norm(q) for c in ("text_a","text_b") for q in train[c] if norm(q)}
    evaluations = {
        "qqp_validation": load_pairs(args.data_dir/"qqp_validation.parquet","question1","question2"),
        "paws_wiki_dev": load_pairs(args.data_dir/"paws_validation.parquet","sentence1","sentence2"),
    }

    out.mkdir(parents=True, exist_ok=True)
    completed_epoch = 0
    resume_checkpoint = None
    if args.resume:
        candidates = []
        for candidate in out.glob("checkpoint-epoch-*"):
            try:
                candidates.append((int(candidate.name.rsplit("-", 1)[1]), candidate))
            except ValueError:
                continue
        if not candidates:
            p.error(f"No completed epoch checkpoint found in {out}")
        completed_epoch, resume_checkpoint = max(candidates, key=lambda item: item[0])
        if not (resume_checkpoint / "training_state.pt").is_file():
            p.error(f"Checkpoint state is missing: {resume_checkpoint / 'training_state.pt'}")
        if completed_epoch >= args.epochs:
            print(f"All requested epochs are already complete ({completed_epoch}/{args.epochs}); will run final evaluation.")

    tokenizer_source = resume_checkpoint / "model" if resume_checkpoint else args.model_dir
    tokenizer = BertTokenizerFast.from_pretrained(tokenizer_source)
    model_source = resume_checkpoint / "model" if resume_checkpoint else args.model_dir
    model = BertForSequenceClassification.from_pretrained(model_source, num_labels=2)
    model.gradient_checkpointing_enable(); model.config.use_cache=False; model.to(device)
    collate = make_collator(tokenizer,args.max_length)
    train_loader = DataLoader(PairDataset(train),batch_size=args.batch_size,shuffle=True,collate_fn=collate,
                              pin_memory=device.type=="cuda")
    eval_loaders = {name:DataLoader(PairDataset(frame),batch_size=max(1,args.batch_size),shuffle=False,
                                    collate_fn=collate,pin_memory=device.type=="cuda")
                    for name,frame in evaluations.items()}
    updates = math.ceil(len(train_loader)/args.grad_accum)*args.epochs
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer,max(1,int(0.06*updates)),updates)
    scaler = torch.amp.GradScaler("cuda",enabled=amp)
    config = {
        "model":"google-bert/bert-base-uncased","model_revision":"86b5e0934494bd15c9632b12f734a8a67f723594",
        "seed":args.seed,"deterministic_cudnn":True,"epochs":args.epochs,"learning_rate":args.learning_rate,
        "batch_size":args.batch_size,"gradient_accumulation":args.grad_accum,
        "effective_batch_size":args.batch_size*args.grad_accum,"max_length":args.max_length,
        "padding":"dynamic per batch","truncation":"longest-first, right side",
        "pair_order":"A then B: [CLS] A [SEP] B [SEP]","threshold":args.threshold,
        "threshold_policy":"predeclared 0.5 unless explicitly set; never tune on PAWS-Wiki test",
        "optimizer":"AdamW, weight_decay=0.01","scheduler":"linear, 6% warmup",
        "mixed_precision_fp16":amp,"gradient_checkpointing":True,
        "training_split":"GLUE QQP train","training_rows":len(train),
        "evaluation_splits":list(evaluations),"untouched_holdouts":["PAWS-Wiki test","QQP hidden-label test"],
        "normalization_for_overlap_groups":"Unicode NFKC, lowercase, trim, collapse whitespace; punctuation retained",
    }
    manifest_path = args.data_dir / "manifest.json"
    if manifest_path.is_file():
        config["data_manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    config["train_source_id_column"] = "source_id" if "source_id" in train.columns else None
    if not args.resume:
        (out/"run_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
        (out/"train_question_set.json").write_text(json.dumps(sorted(train_questions),ensure_ascii=False),encoding="utf-8")
        if "source_id" in train.columns:
            (out/"training_source_ids.json").write_text(json.dumps([int(x) for x in train.source_id]),encoding="utf-8")

    start=time.time(); history=[]; optimizer.zero_grad(set_to_none=True)
    if args.resume:
        state = torch.load(resume_checkpoint / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if "scaler_state_dict" in state:
            scaler.load_state_dict(state["scaler_state_dict"])
        history = state.get("training_history", [])
        rng = state.get("rng_state", {})
        if "python" in rng: random.setstate(rng["python"])
        if "numpy" in rng: np.random.set_state(rng["numpy"])
        if "torch" in rng: torch.set_rng_state(rng["torch"])
        if torch.cuda.is_available() and rng.get("cuda") is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
        print(f"Resuming from completed epoch {completed_epoch}: {resume_checkpoint}", flush=True)
    for epoch in range(completed_epoch, args.epochs):
        model.train(); losses=[]; optimizer.zero_grad(set_to_none=True)
        for step,batch in enumerate(train_loader,start=1):
            batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
            group_start=((step-1)//args.grad_accum)*args.grad_accum
            group_size=min(args.grad_accum,len(train_loader)-group_start)
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp):
                loss=model(**batch).loss/group_size
            losses.append(float(loss.detach().cpu()) * group_size)
            scaler.scale(loss).backward()
            if step%args.grad_accum==0 or step==len(train_loader):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); scheduler.step()
            if step%200==0: print(f"epoch {epoch+1}/{args.epochs} batch {step}/{len(train_loader)} loss {np.mean(losses[-200:]):.4f}",flush=True)
        mean=float(np.mean(losses)); history.append({"epoch":epoch+1,"mean_training_loss":mean})
        print(f"Epoch {epoch+1} mean loss: {mean:.6f}",flush=True)

        # Persist a complete epoch checkpoint before starting evaluation.
        checkpoint_dir = out / f"checkpoint-epoch-{epoch+1}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(checkpoint_dir / "model", safe_serialization=True)
        tokenizer.save_pretrained(checkpoint_dir / "model")
        torch.save({
            "epoch": epoch + 1,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "training_history": history,
            "seed": args.seed,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }, checkpoint_dir / "training_state.pt")
        (checkpoint_dir / "checkpoint_info.json").write_text(
            json.dumps({
                "completed_epoch": epoch + 1,
                "mean_training_loss": mean,
                "checkpoint_contains": [
                    "model weights and config", "tokenizer files",
                    "optimizer state", "scheduler state", "AMP scaler state",
                    "training history", "Python/NumPy/PyTorch RNG states"
                ]
            }, indent=2),
            encoding="utf-8"
        )
        print(f"Saved epoch checkpoint: {checkpoint_dir}", flush=True)

    report={"run_config":config,"training_history":history,"training_seconds":round(time.time()-start,2),"evaluations":{}}
    for name,frame in evaluations.items():
        y,prob=predict(model,eval_loaders[name],device,amp)
        report["evaluations"][name]=metrics(y,prob,args.threshold)
        pred_frame=frame.copy()
        pred_frame["prob_paraphrase"]=prob
        if name=="qqp_validation":
            groups, seen_a, seen_b, group_ids=group_metrics(frame,y,prob,train_questions,args.threshold)
            report["evaluations"][name]["question_overlap_groups"]=groups
            pred_frame["question1_seen_in_train"]=seen_a
            pred_frame["question2_seen_in_train"]=seen_b
            pred_frame["seen_question_count"]=group_ids
            pred_frame["overlap_group"]=[{0:"neither_seen",1:"one_seen",2:"both_seen"}[int(i)] for i in group_ids]
        pred_frame.to_csv(out/f"predictions_{name}.csv",index=False)
        print(name,report["evaluations"][name])
    model.save_pretrained(out/"model",safe_serialization=True); tokenizer.save_pretrained(out/"model")
    report["checkpoint"]="model/"
    (out/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Saved run:",out)

if __name__=="__main__":
    main()
