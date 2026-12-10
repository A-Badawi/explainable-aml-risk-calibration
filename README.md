# Probability Calibration for Explainable AML Risk Scoring

Master's thesis research by **Ahmad Badawi** · M.Sc. Computer Science & Engineering · German International University, 2026 · Thesis grade: A

[Methodology](#methodology) · [Results](#results) · [Explainability](#explainability) · [Reproduction guide](docs/REPRODUCIBILITY.md)

## Why this problem matters

An AML model can identify suspicious transactions successfully while still assigning misleading risk probabilities. In a rare-event setting, those probabilities can influence which transactions investigators prioritize and how they interpret an explanation. My research examines how **post-hoc probability calibration changes both the reliability of risk scores and their interpretation**, without retraining the underlying neural network.

The study uses synthetic transaction data, not confidential banking records. It is an academic experiment, not a production AML or automated compliance system.

## Highlights

| 997,402 | 98.34% | 97.24% |
|---:|---:|---:|
| Test transactions | Lower Brier score with isotonic regression | Lower log loss with isotonic regression |

The improvement percentages are relative to the uncalibrated DNN, based on the saved test-run metrics.

## Methodology

```mermaid
flowchart TD
    A["IBM HI-Large synthetic transactions"] --> B["Class-enriched training"]
    A --> C["Natural-prevalence calibration"]
    A --> D["Natural-prevalence test"]
    B --> E["Preprocessing · SMOTE · DNN"]
    E --> F["Raw risk scores"]
    C --> G["Platt scaling / isotonic regression"]
    F --> G
    G --> H["Calibration and explanation evaluation"]
    F --> H
    D --> H
```

| Partition | Transactions | Laundering | Prevalence |
|---|---:|---:|---:|
| Enriched training | 200,000 | 8,000 | 4.000% |
| Natural calibration | 498,752 | 581 | 0.1165% |
| Natural test | 997,402 | 1,247 | 0.1250% |

- Chunk-based sampling of the large source CSV assigns records to separate pools before enrichment.
- Timestamp-derived features, numerical imputation and robust scaling, and categorical one-hot encoding produce 45 model inputs. Account identifiers are excluded.
- SMOTE is applied to the enriched training partition. A TensorFlow/Keras feedforward DNN uses 128 and 64 hidden units, dropout, a sigmoid output and early stopping.
- Logistic regression on raw scores (Platt-style scaling) and isotonic regression are fitted on the separate calibration sample.
- The held-out natural-prevalence test set is used to assess probability metrics, alert behavior, and changes in SHAP, LIME and partial dependence plots.

## Results

### Probability reliability

| Metric (lower is better) | Uncalibrated | Platt scaling | Isotonic regression |
|---|---:|---:|---:|
| Brier score | 0.070086 | 0.001217 | **0.001164** |
| Log loss | 0.227346 | 0.006690 | **0.006272** |
| Expected calibration error | 0.129728 | 0.000074 | **0.000069** |

Mean predicted risk fell from approximately 13.10% to 0.1176% (Platt) and 0.1185% (isotonic), much closer to the observed 0.1250% prevalence. ECE here uses ten equal-width bins; it can conceal error within the rare-event region, so the notebooks also examine quantile-binned reliability.

![Reliability diagram comparing calibrated and uncalibrated DNN on the natural-prevalence test set](figures_realistic_test/01_full_reliability_diagram.png)

[Zoomed calibrated reliability diagram](figures_realistic_test/calibrated_reliability_quantile_zoomed.png) · [Probability distributions](figures_realistic_test/predicted_probability_histogram_realistic_log.png)

### Detection and alert workload

| Metric | Uncalibrated | Platt | Isotonic |
|---|---:|---:|---:|
| Recall | 84.44% | 84.44% | 85.32% |
| Precision | 1.37% | 1.37% | 1.17% |
| Alert rate | 7.71% | 7.71% | 9.14% |
| Alerts | 76,908 | 76,908 | 91,165 |

Source: [saved natural-prevalence experiment results](results/final_dnn_realistic_test_calibration_results.csv). Rounding follows the saved CSV; the thesis reports a one-transaction difference for the first two confusion matrices (see reproduction notes).

Platt scaling preserves the original alert decisions at the equivalent operating threshold. Isotonic regression introduces tied scores and raises the realized alert volume despite targeting the same alert rate. This is a retrospective, test-score-based operating-point comparison, not a prospective threshold policy. **Better calibrated probabilities do not necessarily mean better detection or fewer false positives.**

## Explainability

I compared three forms of model interpretation before and after calibration:

- **SHAP:** global feature contribution rankings and their changes across probability transformations.
- **LIME:** local explanations for a true positive, false positive and borderline transaction.
- **Partial dependence:** changes in the model's average response to transaction amount and time-related features.

![Top ten SHAP feature comparison](figures_realistic_test/04_shap_top10_comparison_realistic.png)

The saved SHAP rank correlations are 0.694 (uncalibrated vs Platt), 0.502 (uncalibrated vs isotonic) and 0.677 (Platt vs isotonic). This shows that changing the probability mapping can change the interpretation of model outputs. It does not establish that one explanation is inherently more faithful or causal.

[Local true-positive explanation](figures_realistic_test/06_lime_true_positive_realistic.png) · [Amount partial dependence](figures_realistic_test/09_pdp_amount_received_realistic.png) · [SHAP comparison data](results/shap_rank_correlations_realistic.csv)

## Repository structure

| Path | Contents |
|---|---|
| `notebooks/01_create_thesis_grade_samples.ipynb` | Main dataset sampling |
| `notebooks/02_final_dnn_realistic_calibration_test.ipynb` | Main training, calibration, evaluation and XAI experiment |
| `notebooks/04_phase3_reservoir_sample_more_positives.ipynb` | Earlier class-aware sampling experiment |
| `notebooks/final_dnn_full_smote_calibration_xai.ipynb` | Earlier enriched-distribution comparison |
| `results/` | Saved aggregate CSV tables from the original research |
| `figures_realistic_test/` | Main-experiment plots |
| `figures/` | Earlier experiment plots |
| `scripts/summarize_results.py` | Lightweight saved-results check; no dataset or ML framework needed |
| `docs/REPRODUCIBILITY.md` | Environment, data, workflow and limitations |

## Quick start

Inspect the existing research results without downloading the dataset:

```bash
python scripts/summarize_results.py
```

For the notebook workflow, see the [reproduction guide](docs/REPRODUCIBILITY.md). The raw data and model checkpoints are intentionally not distributed. The original notebook environment has not been fully reconstructed or rerun.

## Limitations and future work

- Synthetic, randomly partitioned transactions do not establish performance on real banks, time-shifted data or unseen accounts.
- SMOTE and preprocessing precede the internal training/validation split in the original implementation. Future work should split first and fit transformations and oversampling on the fitting subset only.
- Only a single DNN architecture and two calibrators were studied in the main experiment.
- Explanation comparisons describe model behavior, not causality or proven improvement in analyst decisions.
- Future work could evaluate graph models, temporal splits, calibration under drift, independent threshold selection and analyst-in-the-loop validation.

## Data and academic reference

- Ahmad Badawi, *The Role of Probability Calibration in Explainable Deep Learning for Anti-Money Laundering*, master's thesis, German International University, 29 June 2026.
- Erik Altman, [IBM Transactions for Anti Money Laundering (AML)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), 2023. See [IBM AML-Data](https://github.com/IBM/AML-Data) for dataset information and licensing.
- Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*, NeurIPS 2023.

Research code and artifacts are provided for review; no open-source license has been assigned in this draft.
