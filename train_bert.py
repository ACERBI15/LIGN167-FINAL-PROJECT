"""Fine-tune BERT on IMDb for LIGN 167 (binary sentiment).

Setup (from our proposal): bert-base-uncased, [CLS] -> linear layer, cross-entropy,
AdamW, lr 2e-5, batch size 16, 3 epochs. Validation accuracy and macro F1 are logged
after every epoch, and the epoch with the best validation macro F1 is used for testing.

Input: the shared data made by 01_data_prep.ipynb (data_out/ + imdb_data.py).
Output (in --out_dir):
    metrics.json             validation scores per epoch, best epoch, test scores
                             (overall and per length group)
    preds_test_sample.csv    predictions on the 500-review test sample
    preds_test_full.csv      predictions on all 25,000 test reviews
    best_model/              weights of the best epoch
    last_checkpoint.pt       state after the latest epoch, for --resume

Typical run on a GPU (in the background, so closing the browser does not stop it):
    nohup python train_bert.py > bert_log.txt 2>&1 &
    tail -f bert_log.txt
If GPU memory runs out, keep the effective batch size at 16:
    nohup python train_bert.py --batch_size 8 --grad_accum 2 > bert_log.txt 2>&1 &
If the run is interrupted, continue from the last finished epoch:
    nohup python train_bert.py --resume >> bert_log.txt 2>&1 &
"""
import argparse, json, os, random, time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

from imdb_data import load_imdb


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data_out")
    p.add_argument("--out_dir", default="bert_out")
    p.add_argument("--model", default="bert-base-uncased")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch_size", type=int, default=16, help="per step; effective = batch_size x grad_accum")
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--max_len", type=int, default=512, help="510 review tokens + [CLS] + [SEP]")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_amp", action="store_true", help="disable mixed precision on GPU")
    p.add_argument("--skip_full_test", action="store_true", help="only predict the 500-review sample")
    p.add_argument("--resume", action="store_true", help="continue from last_checkpoint.pt")
    p.add_argument("--limit", type=int, default=None, help="debug only: use this many train/val/full-test reviews")
    p.add_argument("--log_every", type=int, default=100)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_loader(df, tok, args, batch_size, shuffle, generator=None):
    enc = tok(df.text.tolist(), truncation=True, max_length=args.max_len)
    items = [{"input_ids": ids, "attention_mask": am, "labels": int(y)}
             for ids, am, y in zip(enc["input_ids"], enc["attention_mask"], df.label_id)]
    if not shuffle:   # sort by length so each eval batch needs little padding; order is restored later
        order = np.argsort([len(x["input_ids"]) for x in items], kind="stable")
        items = [items[i] for i in order]
    else:
        order = None
    loader = DataLoader(items, batch_size=batch_size, shuffle=shuffle, generator=generator,
                        collate_fn=DataCollatorWithPadding(tok))
    return loader, order


def autocast_ctx(device, dtype):
    if dtype is None:
        return torch.autocast(device_type="cpu", enabled=False)
    return torch.autocast(device_type=device.type, dtype=dtype)


@torch.no_grad()
def predict(model, df, tok, args, device, amp_dtype):
    """Returns P(positive) for each row of df, in df's order."""
    model.eval()
    loader, order = make_loader(df, tok, args, args.eval_batch_size, shuffle=False)
    probs = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with autocast_ctx(device, amp_dtype):
            logits = model(**batch).logits
        probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    probs_sorted = np.concatenate(probs)
    out = np.empty_like(probs_sorted)
    out[order] = probs_sorted
    return out


def scores(y_true, y_pred):
    return {"n": int(len(y_true)), "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4)}


def evaluate_and_save(name, df, probs, args):
    df = df.copy()
    df["prob_pos"] = probs.round(6)
    df["pred_id"] = (probs >= 0.5).astype(int)
    df["pred_label"] = np.where(df.pred_id == 1, "pos", "neg")
    df["correct"] = df.pred_id == df.label_id
    cols = ["uid", "label", "label_id", "pred_label", "pred_id", "prob_pos", "correct",
            "n_tokens", "length_group", "length_group_id"]
    df[cols].to_csv(os.path.join(args.out_dir, f"preds_{name}.csv"), index=False)
    res = {"overall": scores(df.label_id, df.pred_id), "by_length_group": {}}
    for gid, g in df.sort_values("length_group_id").groupby("length_group_id", sort=True):
        res["by_length_group"][g.length_group.iloc[0]] = scores(g.label_id, g.pred_id)
    return res


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda" and not args.no_amp:
        # bf16 only on GPUs that support it natively (compute capability >= 8, e.g. A100/RTX 30xx);
        # older GPUs such as the GTX 1080 Ti use fp16 with loss scaling
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
        + f" | mixed precision: {amp_dtype}")
    if device.type == "cpu":
        log("WARNING: no GPU found. Full training on CPU would take days.")

    # ---------- data ----------
    df = load_imdb(args.data_dir)
    train = df[df.split == "train"].reset_index(drop=True)
    val = df[df.split == "val"].reset_index(drop=True)
    test_sample = df[df.in_test_sample].reset_index(drop=True)
    test_full = df[df.split == "test"].reset_index(drop=True)
    if args.limit:
        train = train.sample(n=min(args.limit, len(train)), random_state=args.seed).reset_index(drop=True)
        val = val.sample(n=min(args.limit, len(val)), random_state=args.seed).reset_index(drop=True)
        test_full = test_full.sample(n=min(args.limit, len(test_full)), random_state=args.seed).reset_index(drop=True)
        log(f"DEBUG --limit {args.limit}: results are not meaningful")
    log(f"train {len(train)} | val {len(val)} | test sample {len(test_sample)} | full test {len(test_full)}")

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)

    g = torch.Generator().manual_seed(args.seed)
    train_loader, _ = make_loader(train, tok, args, args.batch_size, shuffle=True, generator=g)
    steps_per_epoch = (len(train_loader) + args.grad_accum - 1) // args.grad_accum
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # linear decay to 0, no warmup (the Hugging Face Trainer default)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    use_scaler = amp_dtype == torch.float16
    try:                                   # PyTorch >= 2.3
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):    # older PyTorch (e.g. 2.2 on Datahub)
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    log(f"effective batch size {args.batch_size * args.grad_accum} | {steps_per_epoch} optimizer steps/epoch")

    history, best_f1, start_epoch = [], -1.0, 1
    ckpt_path = os.path.join(args.out_dir, "last_checkpoint.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
        history, best_f1, start_epoch = ck["history"], ck["best_f1"], ck["epoch"] + 1
        torch.set_rng_state(ck["torch_rng"]); g.set_state(ck["loader_rng"])
        log(f"resumed after epoch {ck['epoch']} (best val macro F1 so far {best_f1})")

    # ---------- training ----------
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast_ctx(device, amp_dtype):
                loss = model(**batch).loss / args.grad_accum
            scaler.scale(loss).backward()
            running += loss.item() * args.grad_accum
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update(); scheduler.step(); optimizer.zero_grad()
            if step % args.log_every == 0 or step == len(train_loader):
                el = time.time() - t0
                log(f"epoch {epoch} step {step}/{len(train_loader)} | loss {running / step:.4f} | "
                    f"{el / 60:.1f} min, ~{el / step * (len(train_loader) - step) / 60:.1f} min left")

        val_probs = predict(model, val, tok, args, device, amp_dtype)
        v = scores(val.label_id, (val_probs >= 0.5).astype(int))
        v.update(epoch=epoch, train_loss=round(running / len(train_loader), 4))
        history.append(v)
        log(f"epoch {epoch} validation: accuracy {v['accuracy']} | macro F1 {v['macro_f1']}")
        if v["macro_f1"] > best_f1:
            best_f1 = v["macro_f1"]
            model.save_pretrained(os.path.join(args.out_dir, "best_model"))
            tok.save_pretrained(os.path.join(args.out_dir, "best_model"))
            log(f"new best epoch {epoch}, saved to best_model/")
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "history": history, "best_f1": best_f1, "torch_rng": torch.get_rng_state(),
                    "loader_rng": g.get_state()}, ckpt_path)
        with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
            json.dump({"args": vars(args), "validation": history}, f, indent=2)

    # ---------- testing with the best epoch ----------
    best_epoch = max(history, key=lambda h: h["macro_f1"])["epoch"]
    log(f"testing with best epoch {best_epoch}")
    model = AutoModelForSequenceClassification.from_pretrained(os.path.join(args.out_dir, "best_model")).to(device)
    results = {"args": vars(args), "validation": history, "best_epoch": best_epoch,
               "device": str(device), "mixed_precision": str(amp_dtype)}
    results["test_sample"] = evaluate_and_save(
        "test_sample", test_sample, predict(model, test_sample, tok, args, device, amp_dtype), args)
    log(f"test sample: {results['test_sample']['overall']}")
    if not args.skip_full_test:
        results["test_full"] = evaluate_and_save(
            "test_full", test_full, predict(model, test_full, tok, args, device, amp_dtype), args)
        log(f"full test: {results['test_full']['overall']}")
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    log("done. Results in " + args.out_dir)


if __name__ == "__main__":
    main()
