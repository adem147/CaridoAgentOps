import argparse
import os
from pathlib import Path

import mlflow
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from models.transformer_cnn import AudioTransformerCNN
from train_decision_tree import (
    DEFAULT_FOLDS_DIR,
    NORMAL_CLASS,
    PATHOLOGICAL_CLASS,
    get_fold_directories,
    load_real_dataset,
)
from visualizations import create_confusion_matrix_figure, create_fold_metrics_figure


def save_model_to_mlflow(
    pathological_recall: float,
    pathological_precision: float,
    normal_recall: float,
    accuracy: float,
    n_folds: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    figure_paths=None,
) -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment("CardioAgent_Experiments")

    with mlflow.start_run(run_name="TransformerCNN"):
        mlflow.log_param("model", "TransformerCNN")
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("cross_validation_folds", n_folds)
        mlflow.log_param("feature_mode", "all")
        mlflow.log_param("class_weight", "balanced")
        mlflow.set_tag("validation_method", "patient_grouped_cross_validation")
        comparison_id = os.getenv("MLFLOW_COMPARISON_ID")
        if comparison_id:
            mlflow.set_tag("comparison_id", comparison_id)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("pathological_recall", pathological_recall)
        mlflow.log_metric("pathological_precision", pathological_precision)
        mlflow.log_metric("normal_recall", normal_recall)
        for figure_path in figure_paths or []:
            mlflow.log_artifact(str(figure_path), artifact_path="figures")

    print("Experiment logged successfully!")


def train_only_transformer_cnn(
    folds_dir: str | Path,
    epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 0.001,
) -> AudioTransformerCNN:
    """Evaluate the transformer on fixed folds, then fit a final model on all data."""
    fold_dirs = get_fold_directories(folds_dir)
    print(f"--- TransformerCNN {len(fold_dirs)}-Fold Cross-Validation ---")

    datasets = [
        (fold_dir.name, *load_real_dataset(folds_dir, split=fold_dir.name))
        for fold_dir in fold_dirs
    ]
    all_predictions: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    fold_metrics: list[dict[str, float]] = []

    for test_index, (fold_name, X_test, y_test) in enumerate(datasets):
        X_train = np.concatenate(
            [X for index, (_, X, _) in enumerate(datasets) if index != test_index]
        )
        y_train = np.concatenate(
            [y for index, (_, _, y) in enumerate(datasets) if index != test_index]
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = AudioTransformerCNN(
            input_dim=X_train.shape[1],
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
        )
        model.train(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)

        metrics = {
            "accuracy": float(np.mean(predictions == y_test)),
            "pathological_recall": float(
                recall_score(y_test, predictions, pos_label=PATHOLOGICAL_CLASS, zero_division=0)
            ),
            "pathological_precision": float(
                precision_score(y_test, predictions, pos_label=PATHOLOGICAL_CLASS, zero_division=0)
            ),
            "normal_recall": float(
                recall_score(y_test, predictions, pos_label=NORMAL_CLASS, zero_division=0)
            ),
        }
        fold_metrics.append(metrics)
        all_predictions.append(predictions)
        all_targets.append(y_test)
        print(
            f"{fold_name}: accuracy={metrics['accuracy']:.4f}, "
            f"pathological_recall={metrics['pathological_recall']:.4f}, "
            f"normal_recall={metrics['normal_recall']:.4f}"
        )

    aggregate_metrics = {
        metric: float(np.mean([result[metric] for result in fold_metrics]))
        for metric in fold_metrics[0]
    }
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_predictions)
    print("\n--- Mean cross-validation metrics ---")
    for metric, value in aggregate_metrics.items():
        print(f"{metric}: {value:.4f}")
    print("\nClassification Report (all held-out predictions):")
    print(classification_report(y_true, y_pred, zero_division=0))
    print("\nConfusion Matrix (all held-out predictions):")
    print(confusion_matrix(y_true, y_pred))

    figure_paths = [
        create_fold_metrics_figure(
            "TransformerCNN", [name for name, _, _ in datasets], fold_metrics
        ),
        create_confusion_matrix_figure("TransformerCNN", y_true, y_pred),
    ]
    save_model_to_mlflow(
        **aggregate_metrics,
        n_folds=len(fold_dirs),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        figure_paths=figure_paths,
    )

    final_X = np.concatenate([X for _, X, _ in datasets])
    final_y = np.concatenate([y for _, _, y in datasets])
    final_scaler = StandardScaler()
    final_model = AudioTransformerCNN(
        input_dim=final_X.shape[1],
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )
    final_model.train(final_scaler.fit_transform(final_X), final_y)
    final_model.scaler = final_scaler
    return final_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train TransformerCNN with pre-created patient-aware folds."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_FOLDS_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()

    train_only_transformer_cnn(
        args.dataset_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    print("\nCross-validation and final training successful.")
