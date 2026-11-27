from datetime import datetime
from airflow.decorators import dag, task

@dag(dag_id="hello_test", start_date=datetime(2026, 1, 1), schedule=None, catchup=False)
def hello_test():
    @task
    def say_hello():
        print("Airflow is working")

    say_hello()

hello_test()