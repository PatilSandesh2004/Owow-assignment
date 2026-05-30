import asyncio
import pandas as pd

from config import SETTINGS
from batch_processor import create_batches
from llm_classifier import classify_batch
from evaluator import evaluate_results
from utils import (
    create_output_directory,
    save_results,
    save_failed_cases,
    save_metrics
)


async def main():

    print("Loading dataset...")

    df = pd.read_csv(
        "../data/sentiment_eval_dataset.csv"
    )

    records = df.to_dict(orient="records")

    print(f"Total rows: {len(records)}")

    create_output_directory()

    print("Creating batches...")

    batches = create_batches(
        records,
        SETTINGS.BATCH_SIZE
    )

    print(f"Total batches: {len(batches)}")

    tasks = []

    for batch in batches:

        tasks.append(
            classify_batch(batch)
        )

    print("Running parallel LLM calls...")

    batch_predictions = await asyncio.gather(
        *tasks
    )

    print("Processing predictions...")

    results = []

    for batch, predictions in zip(
        batches,
        batch_predictions
    ):

        for row in batch:

            sample_id = str(row["id"])

            predicted_label = predictions.get(
                sample_id,
                "unknown"
            )

            result = {
                "id": row["id"],
                "snippet": row["snippet"],
                "actual": row["label"],
                "predicted": predicted_label,
                "correct": (
                    row["label"] == predicted_label
                )
            }

            results.append(result)

    print("Evaluating results...")

    metrics = evaluate_results(results)

    print(
        f"\nAccuracy: "
        f"{metrics['accuracy']:.2f}"
    )

    save_results(results)

    save_failed_cases(
        metrics["failed_cases"]
    )

    save_metrics(metrics)

    print("\nEvaluation completed.")


if __name__ == "__main__":

    asyncio.run(main())