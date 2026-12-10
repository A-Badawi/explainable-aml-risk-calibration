# Reproduction guide

## Environment

The final notebooks report Python 3.10.19. The uploaded requirements file was empty; the new requirements list is reconstructed from imports and versions are not pinned or tested against the historical environment. Use a fresh Python 3.10 environment and record the actual resolved versions when reproducing.

Run from the repository root:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter lab notebooks
```

The notebooks use paths relative to their own directory. Keep their working directory at `notebooks/`.

## Main workflow

1. Obtain the IBM HI-Large transaction CSV from the [original dataset listing](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) under its applicable data terms. Place `HI-Large_Trans.csv` in `data/`. Expect substantial storage, memory and runtime requirements; the original project was about 19 GB including data and environment.
2. Run `01_create_thesis_grade_samples.ipynb` to create the training, calibration and test CSVs. The target pool sizes are 200k, 500k and 1M; actual natural-prevalence pools may be smaller (the reported run yielded 498,752 and 997,402). Seed: 42.
3. Run `02_final_dnn_realistic_calibration_test.ipynb` to train the neural network, fit calibrators, evaluate probabilities, and generate plots. SHAP KernelExplainer and large inference batches can take significant time.
4. Generated data, scores and model weights stay in `data/`. Plots are written to `figures_realistic_test/`. Use a separate working copy if you want to preserve the published plots exactly.
5. The earlier enriched comparison can be explored via `04_phase3_reservoir_sample_more_positives.ipynb` followed by `final_dnn_full_smote_calibration_xai.ipynb`. Its distribution and results differ from the main study; do not compare metrics directly across those test sets.

## Saved artifacts and scope

The results folder contains original aggregate CSVs, including earlier exploratory phases, saved as a separate snapshot so reruns do not silently overwrite the recorded values. Main experiment tables include `final_dnn_realistic_test_calibration_results.csv`, `shap_rank_correlations_realistic.csv`, `shap_top10_comparison_realistic.csv`, and the corresponding LIME/PDP summaries. Earlier preliminary phase CSVs and threshold sweep are retained as historical context, not as evidence of superiority between distributions.

The final thesis reports 1,054 true positives versus 1,053 in the uploaded main CSV for both uncalibrated and Platt cases. The README uses the uploaded CSV consistently for operational metrics and the thesis for partition sizes and mean probabilities. The difference is not reconciled by rerunning the experiment; the raw predictions were not included.

The main notebook's LIME case summary is a manually recorded snapshot from the original run, not automatically recomputed from new model predictions. The original research used random sampling and seeds, but hardware, libraries and random initialization can still affect results. Exact numerical reproduction is not guaranteed.

## Packaging changes

- Four original notebooks retained; outputs, execution counts and machine-specific notebook metadata cleared.
- Main notebook: added a brief introductory note, made the globals inspection iterate over a list snapshot, removed four redundant trailing diagnostic/scratch cells after the completed figures and tables (one had a recorded error).
- Replaced the earlier comparison notebook’s inline pip-install command with a comment pointing to the requirements file.
- Earlier exploratory notebooks, duplicate PDF plots, raw data, prediction arrays, virtual environment, binary model weights and thesis manuscript not included.
- New README, dependencies, ignore rules and saved-results check are portfolio documentation/support additions rather than original thesis contributions.

Validation performed during packaging: notebook JSON and Python syntax, file references, archive integrity and numerical consistency of the saved result table. Training and notebook execution were not performed; the necessary multi-GB data and historical software environment are absent.

## Important experimental caveats

- The disjoint sampling masks allocate source rows to separate pools, but do not establish account-level or time-based isolation.
- Preprocessing and SMOTE are performed before splitting the enriched training data into fitting and internal validation sets; synthetic neighbors and fitted transformations may make validation optimistic. The main calibration/test pools remain separate from this process.
- Equivalent alert-rate thresholds are derived retrospectively from test scores; isotonic ties change actual alert counts. An operational model should choose thresholds independently and evaluate them prospectively.
- ECE based on wide bins can hide within-bin miscalibration; use the reliability curves and alternative bin sizes alongside it.
