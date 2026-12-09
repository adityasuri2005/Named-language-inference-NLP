# Task 3 Report: Native Odia Training (NLI)

**Group:** 9
**Task assigned:** Natural Language Inference (entailment / neutral / contradiction), Native Odia
**Model:** `ai4bharat/IndicBERTv2-MLM-only`, freshly downloaded from the Hugging Face hub
and fine-tuned for 3-way classification. No earlier fine-tuned or saved model was
used, and no benchmark (IndicXNLI) data was mixed in.

Per the instruction to reuse the Task 1 settings, only the training data (Native
Odia training pool) and the validation data (taken from that pool) differ from Task 1.

## 1. Training settings

**Two runs are reported separately, as the TA asked.** They share all settings and
differ only in training length. **Run A** uses the same number of epochs as the
Task 1 model: its checkpoint (step 18405) has about 1.5 epochs of training, so Run A
stops at 1.5 epochs (36 steps) with the 6-epoch schedule kept, as in the Task 1
run. **Run B** trains the full 6-epoch schedule configured in Task 1.

| | Run A: 1.5 epochs | Run B: 6 epochs |
|---|---|---|
| Best validation accuracy | 37.93% (epoch 1.44) | 94.25% (epoch 4.8) |
| **Native test accuracy** | **36.74%** | **76.52%** |
| Native test macro-F1 | 23.62% | 74.65% |
| Output folder | `native_nli_run/` | `native_nli_run_6epochs/` |

| Setting | Task 1 | Task 3 (Runs A and B) |
|---|---|---|
| Random seed | 42 | 42 |
| Batch size | 32 | 32 |
| Learning rate | 3e-5 | 3e-5 |
| Epochs trained | 1.5 (checkpoint 18405 of a 6-epoch schedule) | A: 1.5 (step 36 of a 6-epoch schedule); B: all 6 |
| Weight decay | 0.01 | 0.01 |
| Warmup | 10% of total steps | 10% of total steps (14 steps) |
| Evaluation / checkpointing | every half epoch | every half epoch (every 12 steps) |
| Early stopping | patience 3 evaluations | patience 3 evaluations |
| Max sequence length | 128 tokens | 128 tokens |
| Preprocessing | sentence-pair tokenization, truncation, dynamic padding | same |
| Optimizer | AdamW (Trainer default) | AdamW (Trainer default) |
| fp16 | on | on |
| Checkpoint selection | validation accuracy | validation accuracy |

The settings were fixed in advance and not tuned. Two caveats about "same as
Task 1": the original Task 1 run (22 Sep) did not record its callbacks, so patience
and evaluation frequency are taken from `train_benchmark.py`; and the current
`train_benchmark.py` defaults fp16 off, while the run behind the reported Task 1
checkpoint had it on, which is what was matched here.

| Environment | Value |
|---|---|
| Hardware | Google Colab, Tesla T4 GPU (15 GB) |
| Training time | Run A: not recorded. Run B: 238.6 seconds |
| Library versions | Run A: not recorded. Run B: transformers 5.24.0, torch 2.14.1+cu130 |

Full configurations: `native_nli_run/results/experiment_config.json` (Run A) and `native_nli_run_6epochs/results/experiment_config.json` (Run B).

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

### Run A (1.5 epochs, same epoch count as Task 1)

| Metric | Value |
|---|---|
| **Accuracy** | **36.74%** |
| Macro-F1 | 23.62% |
| Best validation accuracy (epoch 1.44) | 37.93% |

With 264 test examples, the accuracy has a margin of roughly ±5 points; chance is 33.3%.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| entailment | 0.8000 | 0.0455 | 0.0860 | 88 |
| neutral | 0.8333 | 0.0568 | 0.1064 | 88 |
| contradiction | 0.3478 | 1.0000 | 0.5161 | 88 |

Confusion matrix (rows = true, columns = predicted; entailment / neutral / contradiction):

```
[[ 4,  1, 83],
 [ 1,  5, 82],
 [ 0,  0, 88]]
```

The model predicts "contradiction" for almost every example. At 1.5 epochs it has
had only 36 optimizer steps on 783 rows (the Task 1 model had 18,405 steps), with
the learning rate still near its peak, so it had barely begun to learn. Matching the
epoch count does not match the amount of training, and this run says little about
what the native training data can achieve. The 48.1-point difference from Task 2
(84.85%) should not be read as a translationese effect.

### Run B (6 epochs, full schedule)

All 6 epochs run, best checkpoint at epoch 4.8. Accuracy **76.52%**, macro-F1
74.65%, best validation accuracy 94.25%.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| entailment | 0.8478 | 0.4432 | 0.5821 | 88 |
| neutral | 0.6967 | 0.9659 | 0.8095 | 88 |
| contradiction | 0.8125 | 0.8864 | 0.8478 | 88 |

```
[[39, 32, 17],
 [ 2, 85,  1],
 [ 5,  5, 78]]
```

Training took 238.6 seconds (transformers 5.24.0, torch 2.14.1+cu130). Run B has
more training than the Task 1 checkpoint, so the 8.33-point difference from Task 2
(84.85%), over 264 examples and not tested for significance, mixes the effect of the
training data with the effect of training length.

## 4. Notes

- **Validation versus test (Run B).** Its validation accuracy (94.25%) is much
  higher than its test accuracy (76.52%). The validation set is small (87 examples), and the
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
  was rerun for 6 epochs (Run B, 76.52%) and then, on the TA's instruction to match
  the epoch count of Task 1, for 1.5 epochs (Run A, 36.74%). The TA then asked for
  both to be reported separately. The first attempt is not reported as a result.

## Files

Run A: `native_nli_run/final_model/` (weights, tokenizer, config) and
`native_nli_run/results/`: **not yet available.** Run A's output was written to Colab's
local disk and lost when the runtime reset; the Run A numbers above come from the
printed summary only. A rerun will be uploaded when a GPU is available.
Planned contents: `native_nli_run/results/native_training_results.json`,
`native_nli_run/results/predictions_test.csv`,
`native_nli_run/results/split_assignment.csv`,
`native_nli_run/results/experiment_config.json`.

Script: `train_native.py`.

Run B: `native_nli_run_6epochs/` (same files; model download:
https://drive.google.com/drive/folders/1zdLHHwLXF5JKIBqywI_TajYMN5pjkXDC?usp=sharing).
