"""
Task 3 - Native Odia training (NLI, Group 9).

Fine-tunes a FRESH copy of the assigned pre-trained model on the Native Odia
training file, then evaluates once on the unchanged Native Odia test file.

Rules from the course slide this script enforces:
  * The pre-trained model is downloaded from the Hugging Face hub again. No
    earlier fine-tuned or saved model is used (a local path is rejected).
  * No benchmark (IndicXNLI) data is touched.
  * The validation split is carved out of the TRAINING file only, grouped by
    premise (source_id) so the three hypotheses written for one premise never
    land on both sides of the split.
  * The test file is not even opened until training and model selection are
    finished, and it is scored exactly once. Model selection and early stopping
    use validation accuracy only.
  * Training settings are the same as Task 1 (train_benchmark.py): learning
    rate 3e-5, batch size 32, up to 6 epochs, weight decay 0.01, 10% warmup,
    max sequence length 128, AdamW, seed 42, fp16 on (as in the Task 1 run
    behind the reported checkpoint), evaluation and checkpointing every half
    epoch, early stopping patience 3 evaluations, and best checkpoint chosen by
    validation accuracy. Only the training data and the validation data (taken
    from the Native Odia training pool) differ from Task 1.

Usage (Colab / any GPU machine):
    python train_native.py \
        --train_file native_train.jsonl \
        --test_file  native_test.jsonl \
        --output_dir ./native_nli_run \
        --seed 42

Outputs (in --output_dir):
    final_model/                 best-by-validation model + tokenizer + config
    results/native_training_results.json
    results/predictions_test.csv
    results/split_assignment.csv
    results/experiment_config.json
"""
import argparse
import inspect
import json
import os
import random
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

HUB_MODEL = "ai4bharat/IndicBERTv2-MLM-only"
LABELS = ["entailment", "neutral", "contradiction"]  # ids 0 / 1 / 2, same scheme as Tasks 1-2
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
ID2LABEL = {i: name for name, i in LABEL2ID.items()}
MAX_SEQ_LEN = 128


# --------------------------------------------------------------------------- data
def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    missing = {"id", "source_id", "premise", "hypothesis", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}; has {list(df.columns)}")
    bad = sorted(set(df["label"]) - set(LABELS))
    if bad:
        raise ValueError(f"Unexpected labels in {path}: {bad}")
    df = df[["id", "source_id", "premise", "hypothesis", "label"]].copy()
    df["label_id"] = df["label"].map(LABEL2ID)
    return df


def grouped_split(df, val_fraction, seed):
    """Hold out whole premises (source_id) for validation."""
    groups = sorted(df["source_id"].unique())
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_val = max(1, round(len(groups) * val_fraction))
    val_groups = set(groups[:n_val])
    is_val = df["source_id"].isin(val_groups)
    train_df, val_df = df[~is_val].copy(), df[is_val].copy()
    assert not (set(train_df["source_id"]) & set(val_df["source_id"])), "premise leaked across split"
    return train_df, val_df


def label_counts(df):
    c = Counter(df["label"])
    return {name: int(c.get(name, 0)) for name in LABELS}


class NLIDataset(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer):
        self.enc = tokenizer(df["premise"].tolist(), df["hypothesis"].tolist(),
                             truncation=True, max_length=MAX_SEQ_LEN)
        self.labels = df["label_id"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


class StopAtStep(TrainerCallback):
    """Stop training once `stop_step` is reached, WITHOUT changing the learning-rate
    schedule (which stays the full --num_train_epochs schedule, as in Task 1).
    The evaluation and checkpoint at `stop_step` still happen before training ends,
    and the best checkpoint by validation accuracy is restored afterwards."""

    def __init__(self, stop_step):
        self.stop_step = stop_step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.stop_step:
            control.should_training_stop = True
        return control


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    return {"accuracy": accuracy_score(labels, np.argmax(logits, axis=-1))}


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_file", required=True, help="Native Odia NLI training file (.jsonl)")
    p.add_argument("--test_file", required=True, help="Native Odia NLI test file (.jsonl), unchanged")
    p.add_argument("--output_dir", default="./native_nli_run")
    p.add_argument("--model_name", default=HUB_MODEL)
    p.add_argument("--allow_other_model", action="store_true",
                   help="Debugging only: permit a model other than the hub model (e.g. a local test model).")
    p.add_argument("--group", default="9")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_fraction", type=float, default=0.10,
                   help="Fraction of training PREMISES held out for validation.")
    # Defaults below are the Task 1 settings (train_benchmark.py). Do not change them
    # for the Task 3 run.
    p.add_argument("--learning_rate", type=float, default=3e-5)
    p.add_argument("--train_batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.10)
    p.add_argument("--num_train_epochs", type=int, default=6)
    p.add_argument("--patience", type=int, default=3, help="Early stopping patience, in evaluations.")
    p.add_argument("--eval_steps_fraction", type=float, default=0.5,
                   help="Evaluate and checkpoint every this fraction of an epoch (Task 1: 0.5).")
    p.add_argument("--stop_after_epochs", type=float, default=None,
                   help="Stop after this many epochs of training while keeping the full "
                        "--num_train_epochs learning-rate schedule. Task 1's reported checkpoint "
                        "(step 18405) is 1.5 epochs into a 6-epoch run, so use 1.5 to match it.")
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                   help="On by default, as in the Task 1 run behind the reported checkpoint "
                        "(use --no-fp16 to turn it off).")
    p.add_argument("--limit_premises", type=int, default=None,
                   help="Debugging only: keep this many training premises.")
    args = p.parse_args()

    # Rule: fresh pre-trained weights from the hub, never an earlier saved model.
    if args.model_name != HUB_MODEL or os.path.exists(args.model_name):
        if not args.allow_other_model:
            raise SystemExit(
                f"--model_name must be the hub model '{HUB_MODEL}' (fresh download). "
                "Earlier fine-tuned or saved models are not allowed for this task."
            )

    set_seed(args.seed)
    results_dir = os.path.join(args.output_dir, "results")
    final_dir = os.path.join(args.output_dir, "final_model")
    os.makedirs(results_dir, exist_ok=True)

    # ---- training file only: split into train / validation ----
    full_train = read_jsonl(args.train_file)
    if args.limit_premises:
        keep = sorted(full_train["source_id"].unique())[: args.limit_premises]
        full_train = full_train[full_train["source_id"].isin(keep)].copy()
    train_df, val_df = grouped_split(full_train, args.val_fraction, args.seed)

    print(f"Training file : {len(full_train)} rows, {full_train['source_id'].nunique()} premises")
    print(f"  train       : {len(train_df)} rows, {train_df['source_id'].nunique()} premises, {label_counts(train_df)}")
    print(f"  validation  : {len(val_df)} rows, {val_df['source_id'].nunique()} premises, {label_counts(val_df)}")

    split_rows = pd.concat([train_df.assign(split="train"), val_df.assign(split="validation")])
    split_rows[["id", "source_id", "label", "split"]].to_csv(
        os.path.join(results_dir, "split_assignment.csv"), index=False)

    # ---- model: fresh download ----
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)

    train_ds, val_ds = NLIDataset(train_df, tokenizer), NLIDataset(val_df, tokenizer)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Same step arithmetic as train_benchmark.py (Task 1).
    steps_per_epoch = max(1, len(train_ds) // args.train_batch_size)
    eval_steps = max(1, int(steps_per_epoch * args.eval_steps_fraction))
    total_steps = steps_per_epoch * args.num_train_epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio)) if args.warmup_ratio > 0 else 0
    stop_step = None
    if args.stop_after_epochs:
        # Round up to an evaluation point, so the final evaluation/checkpoint is a full interval
        # (Task 1's step 18405 is 3 half-epoch evaluation intervals).
        stop_step = -(-int(round(args.stop_after_epochs * steps_per_epoch)) // eval_steps) * eval_steps
        print(f"Training will stop at step {stop_step} (= {stop_step // eval_steps} evaluation "
              f"intervals); the schedule stays the full {args.num_train_epochs}-epoch one.")

    # Version-tolerant TrainingArguments / Trainer (these names changed across releases).
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs = dict(
        output_dir=os.path.join(args.output_dir, "checkpoints"),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        weight_decay=args.weight_decay,
        warmup_steps=warmup_steps,
        num_train_epochs=args.num_train_epochs,
        save_strategy="steps",
        save_steps=eval_steps,
        eval_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_steps=10,
        fp16=args.fp16 and torch.cuda.is_available(),
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    ta_kwargs["eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"] = "steps"
    if "save_only_model" in ta_params:
        ta_kwargs["save_only_model"] = True  # smaller checkpoints, no optimizer state
    training_args = TrainingArguments(**ta_kwargs)

    tr_params = inspect.signature(Trainer.__init__).parameters
    tok_kwarg = {"processing_class": tokenizer} if "processing_class" in tr_params else {"tokenizer": tokenizer}
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,  # validation carved from the training file; nothing else
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)]
        + ([StopAtStep(stop_step)] if stop_step else []),
        **tok_kwarg,
    )

    print("\nStarting fine-tuning on Native Odia train...")
    t0 = time.time()
    trainer.train()
    train_seconds = time.time() - t0

    # ---- model selection is done: check the best checkpoint really was reloaded ----
    best_ckpt = trainer.state.best_model_checkpoint
    best_val = trainer.state.best_metric
    # predict() (not evaluate()) so the early-stopping callback is not triggered a second time.
    final_val = trainer.predict(val_ds, metric_key_prefix="final_val").metrics["final_val_accuracy"]
    reload_ok = best_val is not None and abs(final_val - best_val) < 1e-9
    if not reload_ok:
        print(f"WARNING: reloaded model scores {final_val:.4f} on validation but the best epoch scored "
              f"{best_val}. The best checkpoint may not have been restored; do not trust these results.")

    best_epoch = None
    if best_ckpt:
        best_step = int(best_ckpt.rstrip("/").split("-")[-1])
        for e in trainer.state.log_history:
            if "eval_accuracy" in e and e.get("step") == best_step:
                best_epoch = e.get("epoch")
    val_history = [
        {"epoch": e["epoch"], "step": e["step"], "val_accuracy": e["eval_accuracy"]}
        for e in trainer.state.log_history if "eval_accuracy" in e
    ]

    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    # ---- ONLY NOW open the test file; it is scored exactly once ----
    test_df = read_jsonl(args.test_file)
    test_ds = NLIDataset(test_df, tokenizer)
    pred_out = trainer.predict(test_ds)
    y_true = pred_out.label_ids
    y_pred = np.argmax(pred_out.predictions, axis=-1)
    acc = float(accuracy_score(y_true, y_pred) * 100)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro") * 100)
    report = classification_report(y_true, y_pred, target_names=LABELS, digits=4, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    out = test_df[["id", "premise", "hypothesis", "label"]].copy()
    out["predicted_label"] = [ID2LABEL[int(i)] for i in y_pred]
    out.to_csv(os.path.join(results_dir, "predictions_test.csv"), index=False)

    settings = {
        "model": args.model_name,
        "loaded_from": "Hugging Face hub (fresh pre-trained weights)",
        "group": args.group,
        "task": "Natural Language Inference, Native Odia",
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "train_batch_size": args.train_batch_size,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "warmup_steps": warmup_steps,
        "max_epochs": args.num_train_epochs,
        "stop_after_epochs": args.stop_after_epochs,
        "stopped_at_step_limit": stop_step,
        "early_stopping_patience_evaluations": args.patience,
        "evaluation_and_checkpoint_every_steps": eval_steps,
        "steps_per_epoch_used_for_schedule": steps_per_epoch,
        "same_settings_as_task1": "yes: lr 3e-5, batch 32, 6 epochs, wd 0.01, 10% warmup, max len 128, AdamW, seed 42, fp16, eval every half epoch, patience 3, selection by validation accuracy",
        "max_seq_len": MAX_SEQ_LEN,
        "fp16": bool(ta_kwargs["fp16"]),
        "optimizer": "AdamW (Trainer default)",
        "model_selection": "validation accuracy only (validation carved from the training file, grouped by premise)",
        "val_fraction_of_premises": args.val_fraction,
    }
    results = {
        "settings": settings,
        "data": {
            "train_file": os.path.basename(args.train_file),
            "test_file": os.path.basename(args.test_file),
            "training_file_rows": int(len(full_train)),
            "train_rows": int(len(train_df)),
            "train_premises": int(train_df["source_id"].nunique()),
            "train_label_distribution": label_counts(train_df),
            "validation_rows": int(len(val_df)),
            "validation_premises": int(val_df["source_id"].nunique()),
            "validation_label_distribution": label_counts(val_df),
            "test_rows": int(len(test_df)),
            "test_label_distribution": label_counts(test_df),
        },
        "training": {
            "epochs_run": float(trainer.state.epoch),
            "best_epoch": best_epoch,
            "best_checkpoint": best_ckpt,
            "best_validation_accuracy_pct": None if best_val is None else best_val * 100,
            "best_model_reload_verified": bool(reload_ok),
            "validation_history": val_history,
            "train_seconds": round(train_seconds, 1),
        },
        "test": {
            "accuracy_pct": acc,
            "macro_f1_pct": macro_f1,
            "classification_report": report,
            "confusion_matrix": cm,
            "confusion_matrix_order": LABELS,
        },
    }
    with open(os.path.join(results_dir, "native_training_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(results_dir, "experiment_config.json"), "w") as f:
        json.dump(training_args.to_dict(), f, indent=2, default=str)

    d = results["data"]
    print("\n================ RESULT SUMMARY ================")
    print(f"Model: {settings['model']} | Group {args.group} | Task: NLI (Native Odia)")
    print(f"Settings: batch {args.train_batch_size}, lr {args.learning_rate}, "
          f"epochs run {results['training']['epochs_run']:.1f} of max {args.num_train_epochs}, "
          f"seed {args.seed}, weight decay {args.weight_decay}, warmup {warmup_steps} steps")
    print(f"Train      : {d['train_rows']} rows  {d['train_label_distribution']}")
    print(f"Validation : {d['validation_rows']} rows  {d['validation_label_distribution']}")
    print(f"Test       : {d['test_rows']} rows  {d['test_label_distribution']}")
    print(f"Best epoch {best_epoch}, best validation accuracy "
          f"{results['training']['best_validation_accuracy_pct']:.2f}%")
    print(f"NATIVE ODIA TEST ACCURACY: {acc:.2f}%   (macro-F1 {macro_f1:.2f}%)")
    print(report)
    print("Confusion matrix (rows = true, cols = predicted; order:", LABELS, ")")
    print(cm)
    print(f"\nSaved model to {final_dir} and results to {results_dir}")


if __name__ == "__main__":
    main()
