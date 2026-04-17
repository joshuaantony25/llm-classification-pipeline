import os
import mlflow
import pandas as pd
from datetime import datetime
from classifier import classify
from dotenv import load_dotenv

load_dotenv()

def run_batch_classification(
    input_data: list,
    experiment_name: str = "transaction-classification",
    prompt_version: str = "v1.0"
) -> pd.DataFrame:

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):

        # Log parameters
        mlflow.log_param("prompt_version", prompt_version)
        mlflow.log_param("model", "gpt-4")
        mlflow.log_param("batch_size", len(input_data))
        mlflow.log_param("temperature", 0)

        results = []
        gpt4_count = 0
        fallback_count = 0
        unknown_count = 0

        print(f"Classifying {len(input_data)} records...")

        for i, record in enumerate(input_data):
            result = classify(record["text"])
            result["id"] = record["id"]
            result["timestamp"] = datetime.now().isoformat()
            results.append(result)

            if result["source"] == "gpt4":
                gpt4_count += 1
            else:
                fallback_count += 1

            if result["label"] == "UNKNOWN":
                unknown_count += 1

            print(f"  [{i+1}/{len(input_data)}] {result['label']} — {record['text'][:50]}...")

        # Calculate metrics
        total = len(results)
        gpt4_rate = gpt4_count / total
        fallback_rate = fallback_count / total
        unknown_rate = unknown_count / total

        # Log metrics to MLflow
        mlflow.log_metric("total_records", total)
        mlflow.log_metric("gpt4_success_rate", gpt4_rate)
        mlflow.log_metric("fallback_rate", fallback_rate)
        mlflow.log_metric("unknown_rate", unknown_rate)

        # Build DataFrame
        df = pd.DataFrame(results)

        # Log label distribution
        label_dist = df["label"].value_counts().to_dict()
        for label, count in label_dist.items():
            mlflow.log_metric(f"label_{label.lower()}_count", count)

        # Save results to CSV
        output_path = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(output_path, index=False)
        mlflow.log_artifact(output_path)

        print(f"\nDone!")
        print(f"  GPT-4 success rate: {gpt4_rate:.1%}")
        print(f"  Fallback rate: {fallback_rate:.1%}")
        print(f"  Unknown rate: {unknown_rate:.1%}")
        print(f"  Labels: {label_dist}")
        print(f"  Results saved to: {output_path}")

        return df