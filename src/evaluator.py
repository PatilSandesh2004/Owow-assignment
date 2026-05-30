import pandas as pd

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


def evaluate_results(results):

    df = pd.DataFrame(results)

    actual_labels = df["actual"]

    predicted_labels = df["predicted"]

    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    report = classification_report(
        actual_labels,
        predicted_labels
    )

    matrix = confusion_matrix(
        actual_labels,
        predicted_labels
    )

    failed_cases = df[
        df["actual"] != df["predicted"]
    ]

    return {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": matrix,
        "failed_cases": failed_cases
    }