# OdiaEval — Group 9: Natural Language Inference in Odia

Reproduces a published NLI benchmark result for Odia, then evaluates the same
frozen model on a native (non-translated) Odia test set and reports the gap
(Tasks 1-2). Task 3 then fine-tunes a fresh copy of the model on a Native Odia
training file and scores it on the same native test set.

| | |
|---|---|
| **Task** | Natural Language Inference (entailment / neutral / contradiction) |
| **Dataset** | IndicXNLI, Odia (`or`) for Tasks 1-2; Native Odia NLI training file (870 rows) and test file (264 rows) for Task 3 |
| **Model** | `ai4bharat/IndicBERTv2-MLM-only`, fine-tuned for 3-way classification |
| **Published target** | 72.6% accuracy (Table 16, Doddapaneni et al., 2023, ACL; https://aclanthology.org/2023.acl-long.693/) |
| **Dataset paper** | Aggarwal, Gupta & Kunchukuttan (2022), EMNLP; https://aclanthology.org/2022.emnlp-main.755/ |

## Results

| Evaluation set | Metric | Published target | Our score | Difference |
|---|---|---|---|---|
| Benchmark test (IndicXNLI Odia, 5,010 examples) | Accuracy | 72.6% | **75.21%** | +2.61 pts |
| Native Odia test (264 examples) | Accuracy | N/A | **84.85%** | N/A |

**Translationese gap (benchmark − native): −9.64 points.** The native score is
*higher* than the benchmark score, the opposite of the usual expectation. See
Limitations before reading anything into this.

Per-class F1 (entailment / neutral / contradiction):
- Benchmark: 0.750 / 0.726 / 0.782
- Native: 0.775 / 0.862 / 0.902

Native confusion matrix (rows = true, columns = predicted, order
entailment / neutral / contradiction):

```
[[62, 21,  5],
 [ 2, 84,  2],
 [ 8,  2, 78]]
```
The main error pattern is entailment predicted as neutral (21 of 88).

The 264 native examples are 88 per class. With a set this small, the native
accuracy has a margin of roughly ±4 points.

## The model behind the Task 1-2 numbers

The Task 1-2 scores above come from **the checkpoint at training step 18405** (about 1.5 of up
to 6 configured epochs), not from a completed training schedule.

- Settings (read from the checkpoint's `training_args.bin`, saved as
  `experiment_config.json`): seed 42, learning rate 3e-5, batch size 32,
  weight decay 0.01, fp16 on, up to 6 epochs.
- Validation accuracy of that run, evaluated every half epoch:

  | Step | Validation accuracy |
  |---|---|
  | 6135 | 72.61% |
  | 12270 | 73.37% |
  | **18405** | **74.70%** (the checkpoint used here) |
  | 24540 | 75.94% (weights lost) |
  | 30675 | 76.79% (weights lost; best by validation) |

- Why step 18405: it is the best checkpoint whose weights survived. The
  checkpoints at 24540 and 30675 have their logs but no `model.safetensors`
  (most likely a Drive write failure, not confirmed). Checkpoint choice was
  made from this validation history and file availability, never from test or
  native scores.
- The step counts are consistent with training on the full IndicXNLI Odia train
  split (392,702 examples; 6,135 steps = half an epoch at batch size 32).

## Task 3: fine-tuning on Native Odia training data

A **fresh copy** of `ai4bharat/IndicBERTv2-MLM-only` was downloaded from the
Hugging Face hub and fine-tuned on the Native Odia training file only. No
earlier fine-tuned or saved model (including the Task 1-2 checkpoint) and no
IndicXNLI data were used. The unchanged Native Odia test file (264 examples,
byte-identical to the one used in Task 2) was opened only after training and
model selection were finished, and scored once.

**Two Task 3 runs are reported, separately, as the TA asked.** Both use the same
data, split, seed and settings and differ only in how long they trained:

| | Run A: 1.5 epochs | Run B: 6 epochs |
|---|---|---|
| Purpose | Same epoch count as the Task 1 checkpoint (step 18405, about 1.5 epochs) | The full schedule configured in Task 1 (up to 6 epochs) |
| Optimizer steps | 36 | 144 available; best checkpoint at epoch 4.8 |
| Best validation accuracy | 37.93% (epoch 1.44) | 94.25% (epoch 4.8) |
| **Native test accuracy** | **36.74%** | **76.52%** |
| Native test macro-F1 | 23.62% | 74.65% |
| Output folder | `native_nli_run/` | `native_nli_run_6epochs/` |

Neither run is preferred here. Run A matches Task 1 in epochs but not in number
of updates; Run B has more training than the Task 1 checkpoint. The sections
below describe each.

**Run A: 1.5 epochs.** The Task 1-2 model is the
checkpoint at step 18405, which has about 1.5 epochs of training (see above).
Run A was trained for the same number of epochs. All other settings are the Task 1 settings (only the training
data and the validation data differ): seed 42, learning rate 3e-5, batch size 32,
weight decay 0.01, warmup 14 steps (10% of the 6-epoch schedule, which is kept,
exactly as in the Task 1 run that was stopped at 1.5 epochs), evaluation and
checkpointing every half epoch, early stopping with patience 3 evaluations, max
sequence length 128, AdamW, fp16 on, best checkpoint chosen by validation
accuracy. Training stopped at step 36 (1.5 epochs; `--stop_after_epochs 1.5`).
The same two Task 1 caveats apply: the original Task 1 run's callbacks were not
recorded, so patience and evaluation frequency are copied from
`train_benchmark.py`, and fp16 matches the Task 1 run behind the reported
checkpoint (the current `train_benchmark.py` defaults it off).

**Data:**

| Split | Rows | Premises | Entailment | Neutral | Contradiction |
|---|---|---|---|---|---|
| Training file | 870 | 290 | 290 | 290 | 290 |
| Train (used for fitting) | 783 | 261 | 261 | 261 | 261 |
| Validation (carved from the training file) | 87 | 29 | 29 | 29 | 29 |
| Native Odia test (unchanged) | 264 | 88 | 88 | 88 | 88 |

Each premise has three hypotheses, one per label. Validation was held out as
whole premises (10% of premises, chosen with the seed), so hypotheses written
for one premise never appear on both sides of the split. Train and test share
no premises, ids or hypotheses.

**Run A result on the Native Odia test set (1.5 epochs): accuracy 36.74%, macro-F1
23.62%** (best validation accuracy 37.93%, epoch 1.44). Chance is 33.3%, and
with 264 test examples the margin is roughly ±5 points, so this is close to chance.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| entailment | 0.8000 | 0.0455 | 0.0860 |
| neutral | 0.8333 | 0.0568 | 0.1064 |
| contradiction | 0.3478 | 1.0000 | 0.5161 |

```
[[ 4,  1, 83],
 [ 1,  5, 82],
 [ 0,  0, 88]]
```
(rows = true, columns = predicted, order entailment / neutral / contradiction)

**How to read this.** At 1.5 epochs the Task 3 model has had only 36 optimizer
steps (783 rows at batch size 32), against 18,405 steps for the Task 1 model, and
the learning rate was still near its peak. It had barely started learning: it
predicts "contradiction" for almost every example. Matching the epoch count
therefore does not match the amount of training, and this run says little about
what native Odia training data can achieve. Compared with Task 2 (84.85%), the
difference of 48.1 points should not be read as a translationese effect.

**Run B: 6 epochs.** Task 3 with the full 6-epoch schedule and otherwise identical
settings (all 6 epochs run, 238.6 s). The best checkpoint (epoch 4.8,
validation 94.25%) scored **76.52%** accuracy, macro-F1 74.65%, on the same test
file. Its files are in `native_nli_run_6epochs/`. It has more training than the
Task 1 checkpoint, so the comparison with Task 2 (84.85%, a difference of 8.33
points over 264 examples, not tested for significance) mixes the effect of the
training data with the effect of training length.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| entailment | 0.8478 | 0.4432 | 0.5821 |
| neutral | 0.6967 | 0.9659 | 0.8095 |
| contradiction | 0.8125 | 0.8864 | 0.8478 |

```
[[39, 32, 17],
 [ 2, 85,  1],
 [ 5,  5, 78]]
```

An even earlier attempt with different
settings (lr 2e-5, batch 16, up to 10 epochs, fp16 off; 79.92%) was superseded
and is not used.

**Two observations about the training data** (made from the data, not used to
change the model; they mainly concern Run B):
- Validation scores for Run B (94.25%) were far above its test score
  (76.52%). In the training file 98% of neutral hypotheses are shorter than the
  median non-neutral hypothesis (neutral averages 8.3 words vs about 13 for the
  other labels); in the test file this holds for 81% (9.7 words vs 11.5-12.5). A
  classifier using only hypothesis length reaches 56.9% in cross-validation
  grouped by premise inside the training file (chance is 33%), but 40.5% on the
  test file (diagnostic only). Validation shares the training file's pattern, so
  it is likely optimistic.
- The same two annotators wrote both files, in different proportions (training
  396 / 474 rows, test 54 / 210).

## Repository contents

| File | Purpose |
|---|---|
| `train_benchmark.py` | Fine-tunes the model on the IndicXNLI Odia train split and evaluates once on the benchmark test set |
| `evaluate_native.py` | Loads a saved model and scores it on the native file (inference only) |
| `predict_all.py` | Scores one checkpoint on both test sets and writes all result files below |
| `submission_outputs/predictions_benchmark.csv` | Per-example benchmark predictions (premise, hypothesis, label, predicted_label) |
| `submission_outputs/predictions_native.csv` | Per-example native predictions |
| `submission_outputs/benchmark_results.json` | Benchmark accuracy, classification report, confusion matrix |
| `submission_outputs/native_results.json` | Native accuracy, report, confusion matrix, translationese gap |
| `submission_outputs/experiment_config.json` | Training arguments of the run that produced the checkpoint |
| `train_native.py` | Task 3: fine-tunes a fresh hub model on the Native Odia training file, scores the test file once |
| `native_nli_run/results/native_training_results.json` | Task 3 Run A (1.5 epochs; **not yet available, see below**) settings, counts, label distributions, validation history, test metrics |
| `native_nli_run/results/predictions_test.csv` | Task 3 per-example test predictions |
| `native_nli_run/results/split_assignment.csv` | Which training-file rows went to train / validation |
| `native_nli_run/results/experiment_config.json` | Task 3 training arguments |
| `native_nli_run_6epochs/results/` | Same four files for the additional 6-epoch Task 3 run |
| `TASK3_REPORT.md` | Task 3 report (settings, counts, test metric) |
| `native_train.jsonl`, `03_nli_groups_3_9_updated.jsonl` | Native Odia training file (870 rows) and test file (264 rows), as provided for the course |
| `task1_run_logs/trainer_state.json` | Training history of the Task 1 run (validation accuracy every half epoch), source of the validation table above |
| `requirements.txt` | Dependencies (see Environment) |
| `REPORT_TEMPLATE.md` | Filled Task 1-2 scorecard |

The trained models are **not** stored in this repository (each weights file is
about 1.1 GB).

- **Task 3 model, Run A, 1.5 epochs** (`native_nli_run/final_model`): not available: the output was written to Colab's temporary disk and lost when the session reset; to be uploaded after a rerun (no GPU was available at submission)
- **Task 3 model, Run B, 6 epochs** (`native_nli_run_6epochs/final_model`): https://drive.google.com/drive/folders/1zdLHHwLXF5JKIBqywI_TajYMN5pjkXDC?usp=sharing
- **Task 1-2 model** (checkpoint at step 18405): https://drive.google.com/drive/folders/19pxiFF6Qibq65o0wM6vOhwAb0Y0SC0Dm?usp=sharing

## Reproducing

Evaluate the checkpoint on both test sets (inference only, a few minutes on a
GPU):

```bash
python predict_all.py \
    --model_dir path/to/checkpoint-18405 \
    --test_file indicxnli-test.parquet \
    --native_file 03_nli_groups_3_9_updated.jsonl \
    --label_map '{"entailment":0,"neutral":1,"contradiction":2}' \
    --out_dir submission_outputs
```

Train from scratch:

```bash
python train_benchmark.py --output_dir ./indicbertv2-odia-nli --seed 42 --fp16
```

Task 3 (a few minutes on a GPU; the model is downloaded fresh from the hub; the
defaults are the Task 1 settings, so no hyperparameter flags are needed):

```bash
python train_native.py \
    --train_file native_train.jsonl \
    --test_file 03_nli_groups_3_9_updated.jsonl \
    --output_dir ./native_nli_run \
    --seed 42 \
    --stop_after_epochs 1.5   # Run A; omit this flag for Run B (full 6 epochs)
```

For the Task 1 command above, `--fp16` matches the settings of the run that produced the checkpoint. Note
that the current script defaults to fp16 **off**, because earlier attempts with
fp16 on collapsed to chance accuracy (about 36%) in one run. The cause of that
collapse was not determined, so fp16-on training may or may not converge. Full
training takes hours on a single T4. A fresh run will not necessarily
reproduce the exact checkpoint above (see Limitations).

## Environment

Google Colab with a Tesla T4 GPU (15 GB).

- **Task 3, Run B (6 epochs)** (4 Dec 2026): transformers 5.24.0, torch
  2.14.1+cu130. Training took 238.6 seconds.
- **Task 3, Run A (1.5 epochs)** (8 Dec 2026): not recorded (the run's output files were lost, see Limitations).
- The versions of scikit-learn and pandas were not recorded.
- **Task 1** (training run on 22 Sep 2026): the library versions were not
  recorded. The Task 1-2 evaluation files were generated later with
  `predict_all.py` on Colab, also without recording versions.
- `requirements.txt` pins the versions recorded for the Task 3 run
  (`transformers`, `torch`). The other packages are unpinned because their
  versions were not recorded. The earlier pins (`transformers==4.41.2`,
  `datasets==2.19.1`) came from the original plan and are no longer used.

## Preprocessing

Premise and hypothesis are tokenized as a sentence pair with the model's
tokenizer, truncated to 128 tokens, dynamic padding, no other cleaning. Labels
are 0 = entailment, 1 = neutral, 2 = contradiction. The native file uses string
labels, mapped with the same scheme. The benchmark test labels were never used
in training or checkpoint selection.

## Limitations

- **Single seed (42).** There is no estimate of run-to-run variation. Two runs
  with the same settings and seed gave a collapsed model (35.93% test
  accuracy) and a working one; the reason is unexplained.
- **Incomplete record of the training run.** The run that produced the
  checkpoint did not save its own results file, and it ran with an earlier
  version of `train_benchmark.py` than the one in this repository (the current
  version has compatibility patches for newer `transformers`/`datasets`). The
  dataset repository that run loaded was not recorded. The benchmark result
  files here were created afterwards by evaluating the checkpoint.
- **Not a full training schedule.** The model is a 1.5-epoch checkpoint of a
  run configured for up to 6 epochs.
- **Benchmark score is above the published target.** 75.21% is 2.61 points
  above 72.6%, which is slightly outside a ±2 point tolerance on the high
  side.
- **Native test set is small** (264 examples), and how it was constructed and
  how its difficulty compares with IndicXNLI is not known to us.
- **The negative gap is unexplained.** Possible reasons (a noisier translated
  test set, easier native examples, overlap with training data) were not
  established. Overlap check: none of the 264 native examples
  matches an IndicXNLI Odia train, validation or test example, either by
  exact premise or by exact premise-hypothesis pair (0/264 in every split).
  This only rules out exact string matches. Near-duplicates, paraphrases, or
  independent translations of the same English source sentences would not be
  caught.
- The benchmark test set was scored twice with the same checkpoint (a
  1,000-example sample, then the full set). No changes were made in between.
- In Tasks 1-2 the native evaluation used the frozen model: no training or
  tuning on native data.
- **Task 3 limitations.** Single seed (42). The validation set has only 87
  examples, so selecting the best checkpoint by validation accuracy is noisy,
  and in Run B its 94.25% did not carry over to the test set (76.52%).
  Run A (1.5 epochs) is close to chance (36.74%) because it had only 36
  training steps, so it is not a meaningful comparison with Task 2 (see the Task 3
  section). The settings are Task 1's, not tuned for this data. Differences
  between runs rest on 264 test examples and were not tested for significance.
- **Run A's files are missing.** Run A (1.5 epochs, 36.74%) was run on 8 Dec and its summary was printed and recorded here, but its output folder (weights, predictions, split assignment, config, results JSON) was written to Colab's local disk and lost when the runtime reset, before it was copied to Drive. The Run A numbers in this repository come from the printed summary only and are not backed by per-example files. A rerun (`--stop_after_epochs 1.5`, seed 42) will be uploaded when a GPU is available; its numbers may differ slightly.
- **A first Task 3 attempt was replaced.** An earlier run used different
  settings (learning rate 2e-5, batch size 16, up to 10 epochs, fp16 off,
  evaluation every epoch) and scored 79.92% on the same test file. After the
  instruction to reuse the Task 1 settings, it was rerun for 6 epochs (76.52%), and
  then, on the TA's instruction to match Task 1's epoch count, for 1.5 epochs
  (36.74%). The TA then asked for Runs A and B to be reported separately. The first attempt is not reported as a result.
- **Large files written straight to Google Drive went missing during
  training.** The Task 1 checkpoints at steps 24540 and 30675, and the
  checkpoints (6135 and 12270) of a later, incomplete training attempt, have
  their logs but no model weights, although the Drive had about 101 GB free.
  Files written to Colab's local disk and copied to Drive afterwards (the Task 3
  model) arrived intact. This pattern is consistent with unreliable large
  writes to the Drive mount, but the cause was not established.
