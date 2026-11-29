# Task 3 Report: Native Odia Training (NLI)

**Group:** 9
**Task assigned:** Natural Language Inference (entailment / neutral / contradiction), Native Odia
**Model:** `ai4bharat/IndicBERTv2-MLM-only`, freshly downloaded from the Hugging Face hub
and fine-tuned for 3-way classification. No earlier fine-tuned or saved model was
used, and no benchmark (IndicXNLI) data was mixed in.

## 1. Training settings

| Setting | Value |
|---|---|
| Random seed | 42 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Epochs | up to 10 (all 10 run) |
| Best epoch (kept) | 7 |
| Weight decay | 0.01 |
| Warmup | 49 steps (10% of total steps) |
| Early stopping | patience 3 epochs, on validation accuracy |
| Max sequence length | 128 tokens |
| Optimizer | AdamW (Trainer default) |
| fp16 | off |
| Model selection | validation accuracy only |
| Hardware | Google Colab, Tesla T4 GPU (15 GB) |
| Training time | 276 seconds (about 4.6 minutes) for the 10 epochs |
| Library versions | transformers 5.22.1, torch 2.14.1+cu130 |

These settings were fixed before training and not tuned. Full configuration:
`native_nli_run/results/experiment_config.json`.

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
| **Accuracy** | **79.92%** |
| Macro-F1 | 78.77% |
| Best validation accuracy (epoch 7) | 96.55% |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| entailment | 0.8545 | 0.5341 | 0.6573 | 88 |
| neutral | 0.7350 | 0.9773 | 0.8390 | 88 |
| contradiction | 0.8478 | 0.8864 | 0.8667 | 88 |

Confusion matrix (rows = true, columns = predicted; entailment / neutral / contradiction):

```
[[47, 27, 14],
 [ 2, 86,  0],
 [ 6,  4, 78]]
```

For comparison, the Task 2 model (fine-tuned on translated IndicXNLI, evaluated
frozen on the same file) scored 84.85%. The difference of 4.93 points rests on
264 examples and was not tested for significance.

## 4. Notes

- **Validation versus test.** Validation accuracy (96.55%, 84 of 87) is much
  higher than test accuracy (79.92%). The validation set is small, and the
  training file has a stronger length pattern than the test file: 98% of
  neutral hypotheses in the training file are shorter than the median
  non-neutral hypothesis, versus 81% in the test file. A length-only classifier
  gets 56.9% in grouped cross-validation inside the training file but 40.5% on
  the test file (diagnostic only; it was not used to change the model). The
  model's heavy use of the neutral label (recall 97.7%; 27 of 88 entailment
  examples predicted neutral) is consistent with this, but we did not
  establish that the model relies on it.
- **Single seed (42);** no estimate of run-to-run variation.
- **Annotators.** The same two annotators wrote both files, in different
  proportions (training 396 / 474 rows, test 54 / 210).

## Files

`native_nli_run/final_model/` (weights, tokenizer, config; download:
https://drive.google.com/drive/folders/11ixP-rqMR8ykLSaebd09iLHFowGXwVsT?usp=sharing),
`native_nli_run/results/native_training_results.json`,
`native_nli_run/results/predictions_test.csv`,
`native_nli_run/results/split_assignment.csv`,
`native_nli_run/results/experiment_config.json`, `train_native.py`.
