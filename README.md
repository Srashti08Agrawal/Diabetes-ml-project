# Diabetes 30-Day Readmission Risk

This project estimates whether a hospital encounter for a patient with diabetes will be followed by a readmission within 30 days of discharge. It includes a training notebook and a Streamlit dashboard for exploring model performance and scoring CSV files.

## Dataset

The UCI Machine Learning Repository provides 101,766 inpatient encounters from 130 US hospitals and integrated delivery networks between 1999 and 2008. Variables include demographics, diagnoses, lab results, medications, and previous hospital visits. The notebook treats `readmitted == "<30"` as the positive class and combines `>30` and `NO` into the negative class. [UCI dataset and download](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008)

To rerun training, download and extract the dataset, then place `diabetic_data.csv` at `diabetes+130-us+hospitals+for+years+1999-2008/diabetic_data.csv` relative to the project root.

Dataset attribution goes to Clore, Cios, DeShazo, and Strack (2014). UCI distributes the dataset under CC BY 4.0. [Dataset DOI](https://doi.org/10.24432/C5230J)

## Modeling and results

The notebook handles missing values and derives features such as age midpoints, ICD-9 diagnosis groups, prior visit totals, and medication counts. It groups by patient ID for the train/test split and three-fold cross-validation so encounters from the same patient stay together. It compares a dummy baseline, logistic regression, random forest, and histogram gradient boosting, then tunes a class-weighted histogram gradient boosting classifier.

The saved test set contains 19,773 encounters, with an 11.35% early readmission rate. Recall, precision, and share flagged use a score threshold of 0.55.

| Test metric | Value |
| --- | ---: |
| ROC AUC | 0.675 |
| Average precision (reported as PR-AUC) | 0.238 |
| Recall | 45.32% |
| Precision | 21.17% |
| Encounters flagged | 24.30% |

At this threshold, the model flags about one in four encounters and catches about 45% of early readmissions. About one in five flagged encounters is followed by an early readmission. These results describe a historical test split. The project is an educational prototype and would require external validation before clinical use.

## Run the dashboard

From the project root, in a Python environment with Streamlit, run the following commands. The dashboard uses the checked-in artifacts, so it can display test results without downloading the dataset.

```bash
python -m pip install streamlit pandas numpy matplotlib joblib scikit-learn
python -m streamlit run app.py
```

- **Model performance** shows precision and recall as the threshold changes, a confusion matrix, score distributions, and a view of the highest-scored encounters for a given follow-up capacity.
- **Score patients** accepts the feature columns in [sample_patients.csv](artifacts/sample_patients.csv), including engineered columns. Upload that sample to try scoring and download the resulting scores and flags. The saved pipeline was serialized with scikit-learn 1.9.1. Use the matching version for scoring, or regenerate the artifact with the version in your environment.

## Project files

| Path | Purpose |
| --- | --- |
| [eda.ipynb](eda.ipynb) | Exploratory analysis, feature engineering, model selection, evaluation, and artifact export |
| [app.py](app.py) | Streamlit dashboard and CSV scoring |
| [features.py](features.py) | Helper for transforming raw encounter records into model feature columns |
| [artifacts/](artifacts/) | Saved pipeline, test scores, metrics, and example scoring input |
| [docker-compose.yaml](docker-compose.yaml), [Dockerfile](Dockerfile), [dags/](dags/) | Local Airflow environment and setup-check DAGs |

To rerun the notebook, install `jupyter`, `seaborn`, and `mlflow` alongside the dashboard dependencies. Start a local MLflow server with `mlflow server --host 127.0.0.1 --port 5000` before running the experiment logging cell.
