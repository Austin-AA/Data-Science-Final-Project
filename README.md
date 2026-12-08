# US Accidents Severity Analysis

This project uses Jupyter notebooks to explore the US Accidents dataset and compare classical and neural-network models that predict accident severity.

## Project overview

The workflow loads a 500,000-row US Accidents sample, checks and cleans the data, and engineers time and weather features. It then uses a shared stratified training/holdout split to train models on information available when an accident is first reported. The notebooks evaluate predictions for severity classes 1–4 using accuracy, class-level metrics, macro F1, confusion matrices, and ROC-AUC for a separate severe-versus-nonsevere comparison. The final notebook brings the model results together for interpretation.

## Modeling methods

The project compares eight classical models and three neural models:

- **Logistic Regression** — a linear classifier used as a baseline for multiclass prediction.
- **Decision Tree** — makes predictions through a sequence of feature-based decision rules.
- **Random Forest** — combines many decision trees to improve predictive stability.
- **Gradient Boosting** — builds trees in sequence, with later trees correcting earlier errors.
- **Naive Bayes** — estimates class probabilities using a simplifying conditional-independence assumption.
- **K-Nearest Neighbors (KNN)** — predicts a class from the labels of nearby training examples.
- **XGBoost and LightGBM** — optimized gradient-boosted tree methods designed to train efficiently on tabular data.
- **Multilayer Perceptron (MLP)** — a feed-forward neural network with a hidden layer.
- **Deep feed-forward network** — a fully connected neural network with multiple hidden layers.
- **Tabular neural network with embeddings** — learns compact vector representations for categorical features and combines them with numerical features.

## How models are trained and validated

The cleaning notebook keeps records with a usable severity label, start time, and location, then creates features such as hour, weekday, season, and weather groups. To avoid information leakage, it excludes fields that would not be known at the initial report, including accident end time, end location, and duration. The data is split once using stratification and a fixed seed: 80% for training and 20% for a shared holdout set (400,000 and 100,000 rows for the expected sample). Imputation, encoding, and scaling are fitted on training data and then applied to the holdout data.

The classical models are also compared with three-fold stratified cross-validation on a 12,000-row subset of the training data. TensorFlow neural networks use a 10% validation split within their training data. Final model comparisons use the common holdout set, with accuracy, macro F1, per-class recall, and confusion matrices; ROC-AUC measures the separate Severity 3–4 versus 1–2 task. Since severity classes are imbalanced, macro and per-class metrics help show performance on rarer classes that overall accuracy can hide.

## Requirements

- Python 3.10 or later (use a Python version supported by TensorFlow)
- JupyterLab
- The project CSV described below

## Get the dataset

1. Download the US Accidents dataset from [Kaggle](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents). Kaggle may require an account and acceptance of the dataset's terms.
2. The notebooks expect the **500,000-row sample** named `US_Accidents_March23_sampled_500k.csv`. If the Kaggle download contains a larger source CSV, prepare the 500,000-row sample before proceeding.
3. Extract or copy that CSV into the project root, alongside this README. Do not put it inside `notebooks/`.

The CSV is excluded from Git because it is large and must be downloaded separately.

## Install

From the project root, create and activate a virtual environment.

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the packages needed to run the notebooks:

```bash
python -m pip install --upgrade pip
python -m pip install jupyterlab numpy pandas matplotlib seaborn scikit-learn joblib tensorflow
```

Optional packages enable additional tree models and exploratory plots:

```bash
python -m pip install xgboost lightgbm plotly geopandas
```

## Run the project

Start JupyterLab from the project root:

```bash
jupyter lab
```

Open the notebooks in the `notebooks/` folder and run all cells from top to bottom in this order:

1. `01_data_audit_cleaning.ipynb` — clean the dataset and create shared model/split artifacts.
2. `02_exploratory_analysis.ipynb` — explore the prepared data.
3. `03_classical_models.ipynb` — train and evaluate classical models.
4. `04_neural_network_models.ipynb` — train and evaluate neural models.
5. `05_model_comparison_interpretation.ipynb` — compare results and produce final interpretation.

The model notebooks can take considerable time and memory to run. The notebooks save reusable artifacts under the operating system's temporary directory (`cpts575_us_accidents_artifacts`); run notebook 1 again if those artifacts are missing. Generated report figures are saved in `report_assets/`.

## Project files

- `notebooks/` — data preparation, analysis, modeling, and comparison notebooks.
- `report_assets/` — figures used by the project report.
- `Final_Project_Report.md` and `Final_Project_Report.pdf` — project findings and interpretation.
