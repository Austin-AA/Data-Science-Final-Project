# US Accidents: Traffic Collision Severity Analysis

## Executive summary

This project examined whether accident severity (classes 1–4) could be predicted from location, time, weather, and road-context features available when an accident was first reported. We prepared the supplied 500,000-row US Accidents sample, engineered time and weather features, and compared eight classical classifiers with three neural models on a shared stratified holdout.

The **Random Forest** had the strongest holdout macro F1 (0.4206), while **LightGBM** had the highest accuracy (0.8105). XGBoost and LightGBM had the highest binary ROC-AUC scores (about 0.8026) for the separate Severity 3–4 versus 1–2 task. None of the models met the proposal's 85% accuracy and macro F1 >0.80 goals. Class imbalance is substantial, and high accuracy often came with poor recall for the rarest severity classes.

## Problem and data

### Research question

Can accident severity be estimated from information available at the time an accident is first reported, and which observed location, temporal, weather, and road-context features are most useful for that prediction? The intended use is exploratory support for safety analysis, not a causal explanation or an operational dispatch decision.

### Dataset and preparation

The data are from the US Accidents dataset by Sobhan Moosavi, which covers U.S. traffic accidents from February 2016 through March 2023. This project used the supplied 500,000-row CSV sample rather than processing the full multi-million-row source.

- **Rows retained:** 500,000. The target and required location/time fields were present for the retained records; the project cleaning filters removed no rows from this supplied sample.
- **Target:** `Severity`, with four classes. The class counts were 4,274 (1), 398,142 (2), 84,520 (3), and 13,064 (4), or approximately 0.9%, 79.6%, 16.9%, and 2.6%.
- **Engineered features:** hour, day of week, month, cyclical encodings of hour and weekday, season, broad weather categories, visibility groups, and temperature ranges.
- **Model inputs:** coordinates, weather measurements, road-feature indicators, state, weather, and other start-time context. Numeric values were median-imputed; categorical values were imputed and encoded. Scaling was used for linear and neural models.
- **Leakage control:** accident identifiers, end time, end coordinates, duration/distance, descriptions, and weather timestamps were excluded. The intended prediction point is the initial report, so information only available later was not used.
- **Shared split:** a stratified 80/20 split with seed 42 produced 400,000 training rows and a common 100,000-row holdout.

The environmental-feature histogram below shows temperature distributions by severity. The class counts above show the target imbalance that is central to interpreting every model metric.

![Temperature histograms by severity from the model notebook](report_assets/classical_temperature_histogram.png)

*The Mid-Report-required histogram compares temperature distributions by severity on a reproducible 30,000-row sample. It is descriptive, not evidence that temperature causes severity.*

![Temperature box plots by severity](report_assets/classical_temperature_boxplot.png)

*Box plots suppress outlier markers for readability. The histograms and box plots show substantial temperature overlap between severity classes, so temperature alone does not separate them.*

## Architecture and modeling approach

```mermaid
flowchart LR
    A[Supplied US Accidents CSV] --> B[Select start-time, weather, location, road fields]
    B --> C[Deduplicate IDs; parse time; validate target and required fields]
    C --> D[Feature engineering: hour, weekday, season, weather and visibility groups]
    D --> E[Stratified 80/20 split<br/>400k train / 100k holdout]
    E --> F[Fit preprocessing on training data only<br/>impute, scale and encode]
    F --> G[8 classical classifiers]
    F --> H[3 neural architectures]
    G --> I[Common holdout predictions]
    H --> I
    I --> J[Accuracy, macro metrics, class recall,<br/>confusion matrices and binary ROC-AUC]
    J --> K[Model comparison, interpretation and limitations]
```

Classical preprocessing used median imputation and scaling for numeric inputs, and most-frequent imputation with one-hot encoding for linear models or ordinal encoding for tree models. Neural inputs used imputation and scaling, with one-hot categories for the MLP/deep network and learned categorical embeddings for the tabular embedding model. The same training/holdout indices were reused across candidate models to support fairer comparisons.

The eight classical models were Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, Naive Bayes, K-Nearest Neighbors, XGBoost, and LightGBM. The neural models were an MLP, a deep feed-forward network, and a tabular neural network with categorical embeddings.

## Visualization findings

The predictive notebooks now each include the Mid-Report visualization techniques: histograms, box plots, heatmaps, correlation matrices, and geographic scatter plots. They also include model metric charts. The images below are generated by the executed classical-model notebook; the neural-model notebook contains its own corresponding charts and neural confusion matrix.

![Numeric-feature correlation matrix](report_assets/classical_correlation_matrix.png)

*The correlation matrix shows pairwise linear association among selected numeric and engineered variables; it does not establish causality or capture every nonlinear relationship.*

![Geographic scatter plot of sampled accidents](report_assets/classical_geographic_scatter.png)

*Each point represents one sampled accident, colored by reported severity. The plot is bounded to the contiguous-U.S. map extent for legibility; state counts are sample counts, not exposure-adjusted risk rates.*

The sampled state totals show the largest number of Severity 3–4 records in California (18,624), followed by Texas (8,178), Florida (7,533), New York (5,258), and Georgia (4,796). These totals reflect where records occur in this sample; they are not per-driver, per-mile, or per-trip risk estimates.

## Model performance and test results

### Evaluation design

All eleven models were evaluated on the same 100,000-row holdout. We report accuracy, macro precision, macro recall, macro F1, per-class recall, and confusion matrices. Macro metrics give each class equal weight and therefore expose the effect of under-represented classes better than accuracy alone.

Binary ROC-AUC is reported only for a separate binary task: **Severity 3–4 as positive versus Severity 1–2 as negative**. It is not a four-class ROC-AUC and should not be read as the primary multiclass score.

### Holdout comparison

![Holdout model metrics](report_assets/overall_model_comparison.png)

*The score panels use the same 0–1 scale; models are ordered by holdout macro F1.*

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Binary ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.4072 | 0.3368 | 0.5567 | 0.2784 | 0.6981 |
| Decision Tree | 0.5287 | 0.3343 | 0.5152 | 0.3248 | 0.6972 |
| Random Forest | 0.7561 | 0.4275 | 0.4597 | **0.4206** | 0.7787 |
| Gradient Boosting | 0.7963 | 0.3468 | 0.2502 | 0.2220 | 0.7404 |
| Naive Bayes | 0.2670 | 0.2986 | 0.3746 | 0.1708 | 0.6318 |
| K-Nearest Neighbors | 0.7880 | 0.5129 | 0.2867 | 0.2963 | 0.6698 |
| XGBoost | 0.8092 | 0.6513 | 0.2944 | 0.3055 | **0.8026** |
| LightGBM | **0.8105** | 0.5659 | 0.3028 | 0.3166 | **0.8026** |
| MLP | 0.8038 | 0.4226 | 0.2857 | 0.2875 | 0.7695 |
| Deep Feed-Forward Neural Network | 0.4581 | 0.3431 | **0.5869** | 0.3036 | 0.7296 |
| Tabular Neural Network (Embeddings) | 0.4464 | 0.3420 | 0.5831 | 0.2980 | 0.7226 |

### Per-class recall

| Model | Severity 1 | Severity 2 | Severity 3 | Severity 4 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8433 | 0.3863 | 0.4640 | 0.5331 |
| Decision Tree | 0.5906 | 0.5268 | 0.5562 | 0.3869 |
| Random Forest | 0.3860 | 0.8274 | 0.5433 | 0.0823 |
| Gradient Boosting | 0.0000 | 0.9999 | 0.0008 | 0.0000 |
| Naive Bayes | 0.4199 | 0.1398 | 0.8925 | 0.0463 |
| K-Nearest Neighbors | 0.0374 | 0.9654 | 0.1062 | 0.0379 |
| XGBoost | 0.0374 | 0.9858 | 0.1389 | 0.0157 |
| LightGBM | 0.0503 | 0.9802 | 0.1736 | 0.0073 |
| MLP | 0.0000 | 0.9745 | 0.1640 | 0.0042 |
| Deep Feed-Forward Neural Network | 0.8281 | 0.4411 | 0.5010 | 0.5775 |
| Tabular Neural Network (Embeddings) | 0.8526 | 0.4275 | 0.4980 | 0.5542 |

Random Forest had the best macro F1 and a better balance across the classes than most high-accuracy models, though its Severity 4 recall was still only 0.0823. LightGBM produced the highest accuracy, but its Severity 4 recall was 0.0073. Gradient Boosting predicted nearly every holdout record as Severity 2, yielding 0.7963 accuracy but only 0.2220 macro F1. The accuracy leader is therefore not the most useful model if severe-class detection is the priority.

The deep feed-forward and embedding neural models traded accuracy for substantially better recall on Severities 1 and 4. The MLP, by contrast, almost entirely favored Severity 2. These results show why overall accuracy alone is insufficient for this imbalanced four-class problem.

![Random Forest normalized holdout confusion matrix](report_assets/classical_confusion_matrix.png)

*Rows are actual severity classes and columns are predicted classes; each row is normalized to show within-class recall.*

![Best neural model normalized holdout confusion matrix](report_assets/neural_confusion_matrix.png)

*The neural confusion matrix is for the deep feed-forward network, the neural candidate with the highest macro F1.*

### Classical cross-validation

Classical-model cross-validation used three stratified folds on a 12,000-row development subset drawn only from the training partition. Final model fits still used all 400,000 training rows.

| Classical model | CV accuracy (mean ± SD) | CV macro F1 (mean ± SD) |
|---|---:|---:|
| Logistic Regression | 0.4665 ± 0.0094 | 0.2881 ± 0.0050 |
| Decision Tree | 0.4980 ± 0.0051 | 0.2763 ± 0.0055 |
| Random Forest | 0.7828 ± 0.0058 | 0.3118 ± 0.0061 |
| Gradient Boosting | 0.7960 ± 0.0002 | 0.2221 ± 0.0004 |
| Naive Bayes | 0.1536 ± 0.0414 | 0.1355 ± 0.0177 |
| K-Nearest Neighbors | 0.7878 ± 0.0010 | 0.2339 ± 0.0039 |
| XGBoost | 0.7975 ± 0.0025 | 0.2718 ± 0.0101 |
| LightGBM | 0.7958 ± 0.0045 | 0.2877 ± 0.0143 |

![Classical cross-validation versus holdout macro F1](report_assets/classical_cv_holdout_macro_f1.png)

*Cross-validation scores come from the smaller training-only development subset; holdout scores come from the final common test set. They are useful for comparison but are not perfectly interchangeable estimates because the evaluation samples differ in size.*

The CV comparison supported Random Forest as a better balanced candidate than accuracy-focused boosting in macro F1. Holdout results confirm that it was the best overall by macro F1 among the completed models, though the best CV accuracy came from Gradient Boosting and did not translate to useful minority-class recall.

### Proposal success criteria

- Accuracy of at least 0.85: **not met**; the maximum was LightGBM at 0.8105.
- Macro F1 above 0.80: **not met**; the maximum was Random Forest at 0.4206.
- Geographic concentration identified: **descriptively met**; California had the most sampled severe accidents, but no exposure denominator is available to establish elevated risk.
- Important predictors identified: tree-ensemble impurity importances highlighted location, weather, and road-context inputs. These are predictive associations, not causal effects.

## Optimization

We attempted to improve the usefulness of the models through feature engineering, model-specific preprocessing, class weighting, and candidate-model comparison:

1. **Time and weather features:** cyclical hour/weekday terms, season, weather categories, visibility groups, and temperature ranges were added to represent temporal cycles and reduce raw-category fragmentation.
2. **Rare-class weighting:** Logistic Regression and Decision Tree used balanced class weights; Random Forest used balanced subsample weights; the deep and embedding neural networks used weights derived from the training-label distribution.
3. **Model-specific encodings:** linear and MLP-style models used one-hot categories; tree models used ordinal encoding; the tabular neural model learned embeddings from training categories only.
4. **Candidate settings:** tree depth, leaf size, number of estimators, learning rate, neighbor count, neural widths, dropout, batch sizes, and early stopping were set to bounded values to keep full 400,000-row training feasible. Neural models used early stopping on a training validation split.
5. **Cross-validation:** three-fold stratified CV on a 12,000-row training-only subset was used to compare eight classical approaches before final scoring on the common holdout.

The resulting comparison shows a meaningful trade-off: Random Forest delivered the strongest multiclass macro F1, while LightGBM/XGBoost optimized accuracy and binary severe/non-severe ranking but had very low four-class recall for Severity 4. The class-weighted deep neural models recalled more Severity 4 cases but had lower overall accuracy. The CV/holdout macro-F1 chart above shows this candidate comparison.

We did **not** run a full grid/randomized hyperparameter search, calibrate probabilities, or conduct a controlled with/without-class-weight ablation. Consequently, differences between models cannot be attributed to one optimization choice alone. The following Random Forest feature importances are an interpretation aid, not a causal ranking.

![Random Forest top feature importances](report_assets/random_forest_feature_importance.png)

*Impurity-based importance can favor features with many possible split points and can distribute importance across correlated predictors.*

## Limitations and next steps

- **Imbalanced target:** Severity 2 accounts for about 79.6% of the sample. Severe-class recall remains poor for several high-accuracy models, particularly for Severity 4.
- **Sample and coverage:** results are based on a 500,000-row supplied sample, not the full source dataset. Reporting practices and geographic sampling density may vary across states and time.
- **No exposure denominator:** map points and state totals count sampled accidents, not per-mile, per-trip, or per-driver risk. They cannot establish geographic risk hotspots by themselves.
- **Observational data:** feature importances and correlations describe model associations. They do not prove that weather, location, or infrastructure caused a severity outcome.
- **Validation scope:** the final evaluation uses a single stratified random holdout. A random split may place related regions or time periods in both training and test data; performance on future years or unseen locations could be lower. A temporal and/or geographic holdout and external validation would be stronger deployment tests.
- **Model convergence:** Logistic Regression reached its 250-iteration limit during cross-validation, and the MLP reached its 12-iteration limit. They completed without cell failures, but their optimization may not have fully converged.
- **Operational caution:** severity is the reported target; the project did not assess label reliability, probability calibration, decision costs, fairness across regions, or real-time data availability.

Next steps should prioritize class-sensitive threshold/weight experiments with controlled ablations, probability calibration, temporal and geographic validation, and additional exposure-aware regional analysis. If the application requires only identifying more severe incidents, a separately trained and validated binary Severity 3–4 model could be evaluated alongside the four-class model.

## Reproducibility

The executed notebooks are in [`notebooks/`](notebooks/). Run `01_data_audit_cleaning.ipynb` first to recreate the shared prepared-data artifacts, then `02_exploratory_analysis.ipynb`, `03_classical_models.ipynb`, `04_neural_network_models.ipynb`, and `05_model_comparison_interpretation.ipynb`. The predictive notebooks save their figures in [`report_assets/`](report_assets/). This report supplements, rather than replaces, the detailed per-model confusion matrices and timings in [`Model_Evaluation_Report.md`](Model_Evaluation_Report.md).
