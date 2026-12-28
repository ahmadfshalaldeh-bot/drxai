# Nested group-aware re-training study (Diagnostics revision, Round 1)

This folder answers the reviewers' requests for model selection that is independent of the test data, external validation, comparison backbones, imbalance ablations and complete training records. It runs either on **Colab Pro+** (`00_colab_all.ipynb`, recommended: A100/H100, background execution for up to 24 h) or on **Kaggle Notebooks** (`01_`/`02_` notebooks, free T4 x2 with unattended 12 h sessions). In both cases the laptop can be switched off while training runs.

## Protocol

- **Outer folds.** The five group-disjoint outer folds are those in `fold_assignments.csv`: 35,126 images in 17,563 filename-derived groups, seed 2026.
- **Splits for outer fold k.**
  - Test: fold k. It is never seen before final prediction.
  - Inner validation: fold (k + 1) mod 5. This fold alone drives ReduceLROnPlateau, early stopping and checkpoint selection (macro-F1). It is also the only data used later to fit calibration maps and referral thresholds.
  - Weight fitting: the remaining three folds.
- **Training recipe.** This is the archived recipe:
  - Ben-Graham preprocessing at 512 × 512.
  - ImageNet mean and standard deviation normalisation for training and evaluation.
  - Albumentations augmentation (training only).
  - AdamW (learning rate 1e-4, weight decay 1e-4).
  - Focal loss (α = 1, γ = 2) with an inverse-frequency WeightedRandomSampler.
  - Mixed-precision training and float32 inference.
  - Maximum 20 epochs, early-stopping patience 4.
- **External test set.** The APTOS 2019 training set, with 3,662 images on the same 0–4 ICDR scale. It is predicted by every outer-fold model.

## Run plan

Every run uses the same five outer folds and the same protocol.

| Priority | Runs | Purpose |
|---|---|---|
| 1 | EfficientNet-B4, focal + sampler, outer folds 0–4 | primary model |
| 2 | ResNet-50 and DenseNet-121, focal + sampler, folds 0–4 | comparison backbones |
| 3 | EfficientNet-B4: CE without sampler; focal without sampler; CE with sampler; folds 0–4 | imbalance ablations |

Two runs execute in parallel on "GPU T4 x2". Each run saves its state after every epoch, so the 12-hour session limit only pauses it.

## Steps on Colab Pro+ (recommended)

1. Create a Kaggle API token (kaggle.com → Settings → API → Create New Token) and upload `kaggle.json` to `MyDrive/dr_nested/`.
2. Open `00_colab_all.ipynb` in Colab and select an A100 GPU runtime.
3. Run all with `SMOKE = True`, check the output, then set `SMOKE = False` and Run all again. The browser and the laptop can then be closed.
4. If the 24-hour limit ends the session, Run all again; runs resume from Google Drive.
5. Upload `MyDrive/dr_nested/results_for_analysis.zip` to Claude.

## Steps on Kaggle

1. **Notebook `01_kaggle_preprocess.ipynb`** (CPU, no GPU quota).
   - Attach the Kaggle 2015 training images and the `aptos2019-blindness-detection` competition.
   - Click Save & Run All.
2. **Notebook `02_kaggle_train.ipynb`** (GPU T4 x2, Internet on).
   - Attach the Step 1 output.
   - Run once with `SMOKE = True` (about 20 minutes) to check the setup. Then set `SMOKE = False` and Save & Run All.
3. **Next sessions.** When a session ends, start the next one with the previous output attached, using Copy & Edit if Kaggle will not attach a notebook to itself. Repeat until `runs/STATUS.csv` shows every run as done.
4. **Hand-off.** Download `results_for_analysis.zip` from the Output tab and upload it to Claude. It contains predictions, epoch-wise histories and run metadata, but no model weights.

## What each run writes

Each run writes these files to `runs/<backbone>__<loss>__sampler-<on|off>__outer<k>/`:

- `history.csv`: per epoch, training loss, inner-validation NLL, accuracy, balanced accuracy, macro-F1, QWK, learning rate, time and peak GPU memory.
- `pred_inner_val.csv`, `pred_outer_test.csv` and `pred_external_aptos.csv`: five-class probabilities.
- `run_meta.json`: every setting, the selected epoch, run time, software versions, GPU and the SHA-256 of the checkpoint.
- `best_model.pt`: the checkpoint. It stays in the Kaggle output and is not included in the analysis zip.

## Notes for the Methods section

- **Source images.** If a 1024-pixel resized mirror of the Kaggle 2015 training set is used instead of the full-resolution originals, the Methods must say so. The crop and 512-pixel resize are then applied to the mirror images.
- **Training set size.** The protocol trains each model on three folds (about 60% of images) instead of four.
- **Training-data constraint.** No image from the outer test fold or the external set is used for training, early stopping, checkpoint choice, calibration or thresholds.

## Analysis after training

```
unzip results_for_analysis.zip -d res
python analyze_nested.py --runs res/runs --out results_nested --B 1000 --seed 2026
python make_figures_nested.py --res results_nested
```

`analyze_nested.py` pools the outer-test predictions and reports group-bootstrap 95% intervals (filename-derived groups).
Ordinal isotonic calibration and referral thresholds are fitted on each outer fold's inner-validation predictions only,
then applied to that fold's outer-test images and to APTOS 2019. It also writes per-class, endpoint (image and
either-eye group level), prevalence-adjusted, decision-curve, model-comparison (paired bootstrap on common folds),
external-validation and training-record tables. Ablations are reported for the folds that finished.

## Analyses reported in the revised manuscript

```
# pre-specified model (EfficientNet-B4, focal loss + sampler) with all comparisons and APTOS
python analyze_nested.py --runs res/runs --out results_fs --B 1000 --seed 2026
# full analysis of the post hoc model (EfficientNet-B4, cross-entropy, no sampler)
python analyze_nested.py --runs res/runs --out results_ce --B 1000 --seed 2026 --primary efficientnet_b4,ce,off --skip_comparison
# paired differences between the two models, QC sensitivity analysis and paper figures
python paired_two_models.py res/runs results_fs/paired_ce_minus_fs.csv
python qc_sensitivity.py res/runs results_fs/qc_sensitivity.csv
python make_paper_figures.py --a results_fs --b results_ce --out figures
```
(`paired_two_models.py` and `qc_sensitivity.py` expect `fold_assignments.csv` next to them.)
