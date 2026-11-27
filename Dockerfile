FROM apache/airflow:2.10.5-python3.10
RUN pip install --no-cache-dir scikit-learn pandas mlflow-skinny joblib