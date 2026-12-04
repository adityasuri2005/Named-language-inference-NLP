# Task 3 Report: Native Odia Training (NLI)

**Group:** 9
**Task assigned:** Natural Language Inference (entailment / neutral / contradiction), Native Odia
**Model:** `ai4bharat/IndicBERTv2-MLM-only`, freshly downloaded from the Hugging Face hub
and fine-tuned for 3-way classification. No earlier fine-tuned or saved model was
used, and no benchmark (IndicXNLI) data was mixed in.

Per the instruction to reuse the Task 1 settings, only the training data (Native
Odia training pool) and the validation data (taken from that pool) differ from Task 1.

## 1. Training settings

| Setting | Task 1 | Task 3 (this run) |
|---|---|---|
| Random seed | 42 | 42 |
| Batch size | 32 | 32 |
| Learning rate | 3e-5 | 3e-5 |
| Epochs | up to 6 | up to 6 (all 6 run) |
| Weight decay | 0.01 | 0.01 |
| Warmup | 10% of total steps | 10% of total steps (14 steps) |
| Evaluation / checkpointing | every half epoch | every half epoch (every 12 steps) |
| Early stopping | patience 3 evaluations | patience 3 evaluations |
| Max sequence length | 128 tokens | 128 tokens |
| Preprocessing | sentence-pair tokenization, truncation, dynamic padding | same |
| Optimizer | AdamW (Trainer default) | AdamW (Trainer default) |
| fp16 | on | on |
| Checkpoint selection | validation accuracy | validation accuracy |

Best checkpoint kept: epoch 4.8. The settings were fixed in advance and not tuned.

Two caveats about "same as Task 1": the original Task 1 run (22 Sep) did not record
its callbacks, so patience and evaluation frequency are taken from `train_benchmark.py`;
and the current `train_benchmark.py` defaults fp16 off, while the run behind the
reported Task 1 checkpoint had it on, which is what was matched here.

| Environment | Value |
|---|---|
| Hardware | Google Colab, Tesla T4 GPU (15 GB) |
| Training time | 238.6 seconds (about 4.0 minutes) for the 6 epochs |
| Library versions | transformers 5.24.0, torch 2.14.1+cu130 |

Full configuration: `native_nli_run/results/experiment_config.json`.

## 2. Training and validation counts

The validation split was taken **only from the Native Odia training file**, as
whole premises (10% of the 290 premises, chosen with the seed). Each premise has
three hypotheses, one per label, so grouping by premise keeps a premise's
hypotheses from appearing on both sides of the split.

| Split | Rows | Premises | Entailment | Neutral | Contradiction |
|---|---|---|---|---|---|
| Training file (as provided) | 870 | 290 | 290 | 290 | 290 |
| Train (used for fitting) | 783 | 261 | 261 | 261 | 261 |
| Validation | 87 | 29 | 29 | 29 | 29 |
| Native Odia test (unchanged, not used in training) | 264 | 88 | 88 | 88 | 88 |

The test file is byte-identical to the one used in Task 2. Train and test share
no premises, ids or hypotheses. The split assignment is in
`native_nli_run/results/split_assignment.csv`.

## 3. Task metric on the unchanged Native Odia test set

The test file was opened only after training and model selection were finished,
and scored once.

| Metric | Value |
|---|---|
| **Accuracy** | **76.52%** |
| Macro-F1 | 74.65% |
| Best validation accuracy (epoch 4.8) | 94.25% |

With 264 test examples, the accuracy has a margin of roughly ±5 points.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| entailment | 0.8478 | 0.4432 | 0.5821 | 88 |
| neutral | 0.6967 | 0.9659 | 0.8095 | 88 |
| contradiction | 0.8125 | 0.8864 | 0.8478 | 88 |

Confusion matrix (rows = true, columns = predicted; entailment / neutral / contradiction):

```
[[39, 32, 17],
 [ 2, 85,  1],
 [ 5,  5, 78]]
```

For comparison, the Task 2 model (fine-tuned on translated IndicXNLI, evaluated
frozen on the same file) scored 84.85%. The difference of 8.33 points rests on
264 examples and was not tested for significance.

## 4. Notes

- **Validation versus test.** Validation accuracy (94.25%) is much higher than
  test accuracy (76.52%). The validation set is small (87 examples), and the
  training file has a stronger length pattern than the test file: 98% of
  neutral hypotheses in the training file are shorter than the median
  non-neutral hypothesis, versus 81% in the test file. A length-only classifier
  gets 56.9% in grouped cross-validation inside the training file but 40.5% on
  the test file (diagnostic only; it was not used to change the model). The
  model's heavy use of the neutral label (recall 96.6%; 32 of 88 entailment
  examples predicted neutral) is consistent with this, but we did not
  establish that the model relies on it.
- **Single seed (42);** no estimate of run-to-run variation.
- **Annotators.** The same two annotators wrote both files, in different
  proportions (training 396 / 474 rows, test 54 / 210).
- **A first attempt was replaced.** An earlier Task 3 run used different settings
  (learning rate 2e-5, batch size 16, up to 10 epochs, fp16 off, evaluation every
  epoch) and scored 79.92%. After the instruction to reuse the Task 1 settings it
  was rerun, and the result above is the Task 3 result.

## Files

`native_nli_run/final_model/` (weights, tokenizer, config; download:
https://drive.google.com/drive/folders/1zdLHHwLXF5JKIBqywI_TajYMN5pjkXDC?usp=sharing),
`native_nli_run/results/native_training_results.json`,
`native_nli_run/results/predictions_test.csv`,
`native_nli_run/results/split_assignment.csv`,
`native_nli_run/results/experiment_config.json`, `train_native.py`.
