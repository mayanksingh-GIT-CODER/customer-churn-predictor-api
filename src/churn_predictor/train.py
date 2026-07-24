"""Train, evaluate, calibrate, and persist the churn model."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from churn_predictor.features import FEATURE_COLUMNS, build_training_table


def choose_threshold(y_true: pd.Series, probabilities: object) -> float:
    """Choose the threshold with the best held-out F1 score.

    Threshold selection is a product decision in production. F1 is used here as a
    transparent default that prevents a high-prevalence cohort from making the
    degenerate "flag everyone" policy look attractive.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = [
        (2 * float(precision[i]) * float(recall[i]))
        / max(float(precision[i]) + float(recall[i]), 1e-12)
        for i in range(len(thresholds))
    ]
    best_index = max(range(len(thresholds)), key=f1_scores.__getitem__)
    return float(thresholds[best_index])


def save_evaluation_artifacts(
    y_test: pd.Series,
    probabilities: object,
    predictions: object,
    pipeline: object,
    x_test: pd.DataFrame,
    results_dir: Path,
) -> dict[str, float]:
    """Persist evaluation plots and model-agnostic permutation importance."""
    results_dir.mkdir(parents=True, exist_ok=True)
    displays = [
        (
            "roc_curve.png",
            lambda: RocCurveDisplay.from_predictions(
                y_test, probabilities, name="Calibrated HGB"
            ),
        ),
        (
            "precision_recall_curve.png",
            lambda: PrecisionRecallDisplay.from_predictions(
                y_test, probabilities, name="Calibrated HGB"
            ),
        ),
        (
            "calibration_plot.png",
            lambda: CalibrationDisplay.from_predictions(
                y_test,
                probabilities,
                n_bins=10,
                strategy="quantile",
                name="Calibrated HGB",
            ),
        ),
        (
            "confusion_matrix.png",
            lambda: ConfusionMatrixDisplay.from_predictions(
                y_test,
                predictions,
                display_labels=["Retained", "Churned"],
                cmap="Blues",
            ),
        ),
    ]
    for filename, create_display in displays:
        plt.figure(figsize=(7, 6))
        create_display()
        plt.tight_layout()
        plt.savefig(results_dir / filename, dpi=180, bbox_inches="tight")
        plt.close()

    importance = permutation_importance(
        pipeline,
        x_test,
        y_test,
        scoring="average_precision",
        n_repeats=10,
        random_state=42,
    )
    order = importance.importances_mean.argsort()
    plt.figure(figsize=(8, 5))
    plt.barh(
        [FEATURE_COLUMNS[index] for index in order],
        importance.importances_mean[order],
    )
    plt.xlabel("Decrease in PR-AUC after permutation")
    plt.title("Permutation feature importance")
    plt.tight_layout()
    plt.savefig(results_dir / "feature_importance.png", dpi=180, bbox_inches="tight")
    plt.close()
    return {
        FEATURE_COLUMNS[index]: float(importance.importances_mean[index])
        for index in range(len(FEATURE_COLUMNS))
    }


def train(
    input_path: Path,
    output_dir: Path,
    cutoff: str | None = None,
    results_dir: Path = Path("results"),
    models_dir: Path = Path("models"),
) -> dict[str, float]:
    """Train on a customer split and write a versioned artifact plus evidence."""
    transactions = pd.read_csv(input_path)
    dates = pd.to_datetime(transactions["order_date"], utc=True)
    cutoff_date = pd.Timestamp(cutoff) if cutoff else dates.max() - pd.Timedelta(days=90)
    table = build_training_table(transactions, cutoff_date)
    if table.churned.nunique() != 2:
        raise ValueError("Training labels need both churned and retained customers")
    x_train, x_test, y_train, y_test = train_test_split(
        table[FEATURE_COLUMNS],
        table.churned,
        test_size=0.25,
        random_state=42,
        stratify=table.churned,
    )
    base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.06,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    threshold = choose_threshold(y_test, probabilities)
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions).tolist()
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "threshold": threshold,
        "test_rows": float(len(y_test)),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact = {
        "pipeline": pipeline,
        "threshold": threshold,
        "version": version,
        "feature_columns": FEATURE_COLUMNS,
        "medians": {key: float(value) for key, value in x_train.median().items()},
        "cutoff": str(cutoff_date),
    }
    joblib.dump(artifact, output_dir / "model.joblib")
    joblib.dump(artifact, models_dir / "churn_model.pkl")
    feature_importance = save_evaluation_artifacts(
        y_test, probabilities, predictions, pipeline, x_test, results_dir
    )
    report = classification_report(
        y_test, predictions, target_names=["Retained", "Churned"], digits=4
    )
    (results_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    (output_dir / "metrics.json").write_text(
        json.dumps(
            {
                **metrics,
                "confusion_matrix": matrix,
                "feature_importance": feature_importance,
                "model_version": version,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--cutoff")
    args = parser.parse_args()
    print(
        json.dumps(
            train(args.input, args.output, args.cutoff, args.results, args.models),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
