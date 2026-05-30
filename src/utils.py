import os
import pandas as pd


def create_output_directory():

    """
    Creates outputs folder if it does not exist.
    """

    os.makedirs("../outputs", exist_ok=True)


def save_results(results):

    """
    Saves all predictions to CSV.
    """

    df = pd.DataFrame(results)

    df.to_csv(
        "../outputs/results.csv",
        index=False
    )

    print("results.csv saved")


def save_failed_cases(failed_cases):

    """
    Saves failed predictions separately.
    """

    failed_cases.to_csv(
        "../outputs/failed_cases.csv",
        index=False
    )

    print("failed_cases.csv saved")


def save_metrics(metrics):

    """
    Saves evaluation metrics to text file.
    """

    with open(
        "../outputs/metrics.txt",
        "w"
    ) as file:

        file.write(
            f"Accuracy: {metrics['accuracy']:.2f}\n\n"
        )

        file.write(
            "Classification Report:\n"
        )

        file.write(
            metrics["classification_report"]
        )

        file.write("\n\nConfusion Matrix:\n")

        file.write(
            str(metrics["confusion_matrix"])
        )

    print("metrics.txt saved")