from datetime import datetime
from airflow.decorators import dag, task

@dag(dag_id="check_setup", start_date=datetime(2026, 1, 1), schedule=None, catchup=False)
def check_setup():
    @task
    def check():
        import os, sklearn, pandas, mlflow
        print("sklearn", sklearn.__version__, "pandas", pandas.__version__)
        print(os.listdir("/opt/airflow/project"))

    check()

check_setup()