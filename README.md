# US Accidents Severity Analysis

This project uses Jupyter notebooks to explore the US Accidents dataset and compare classical and neural-network models that predict accident severity.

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
