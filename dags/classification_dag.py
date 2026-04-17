from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator
from datetime import datetime, timedelta
import sys

sys.path.append("/opt/airflow/src")

default_args = {
    "owner": "joshua",
    "retries": 3,
    "retry_delay": timedelta(minutes=5),
}


def extract_records(**context):
    """Read unclassified records from CSV"""
    import pandas as pd
    import os

    input_path = "data/input_transactions.csv"

    if not os.path.exists(input_path):
        print("No input file found")
        return

    df = pd.read_csv(input_path)
    unclassified = df[df["classification"].isna()]
    records = unclassified[["id", "text"]].to_dict(orient="records")

    context["ti"].xcom_push(key="records", value=records)
    print(f"Extracted {len(records)} unclassified records")


def classify_records(**context):
    """Run batch classification"""
    sys.path.append("src")
    from batch_classifier import run_batch_classification

    records = context["ti"].xcom_pull(key="records", task_ids="extract_records")

    if not records:
        print("No records to classify")
        return

    results_df = run_batch_classification(
        input_data=records,
        experiment_name="transaction-classification",
        prompt_version="v1.0"
    )

    context["ti"].xcom_push(
        key="results",
        value=results_df.to_dict(orient="records")
    )


def load_results(**context):
    """Write results back to CSV"""
    import pandas as pd

    results = context["ti"].xcom_pull(key="results", task_ids="classify_records")

    if not results:
        print("No results to load")
        return

    df = pd.DataFrame(results)
    output_path = f"data/classified_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved {len(results)} results to {output_path}")


with DAG(
        dag_id="llm_classification_pipeline",
        default_args=default_args,
        description="LLM-powered blockchain transaction classification",
        schedule_interval="0 */6 * * *",
        start_date=datetime(2024, 1, 1),
        catchup=False,
        tags=["llm", "classification", "gpt4", "blockchain"]
) as dag:
    start = EmptyOperator(task_id="start")

    extract = PythonOperator(
        task_id="extract_records",
        python_callable=extract_records,
        provide_context=True
    )

    classify = PythonOperator(
        task_id="classify_records",
        python_callable=classify_records,
        provide_context=True
    )

    load = PythonOperator(
        task_id="load_results",
        python_callable=load_results,
        provide_context=True
    )

    end = EmptyOperator(task_id="end")

    start >> extract >> classify >> load >> end