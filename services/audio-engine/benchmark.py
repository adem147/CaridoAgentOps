import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

import mlflow
import numpy as np
from visualizations import create_model_comparison_figure

DEPLOYMENT_DIR = Path(__file__).parent / "models"
MODEL_CONFIGS = {
    "DecisionTree": {"feature_mode": "all"},
    "SVM": {"feature_mode": "all"},
    "CustomCNN": {"feature_mode": "mfcc"},
    "TransformerCNN": {"feature_mode": "all"},
}

# Pathological class is assumed to be 1
PATHOLOGICAL_CLASS = 1

def export_to_onnx(model, X_sample: np.ndarray, path: Path) -> None:
    """Export a final model and any required scaler as one ONNX graph."""
    import torch
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    from sklearn.pipeline import Pipeline

    path.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(model.model, "fit"):
        estimator = model.model
        if hasattr(model, "scaler"):
            estimator = Pipeline([("scaler", model.scaler), ("model", estimator)])
        initial_type = [('float_input', FloatTensorType([None, X_sample.shape[1]]))]
        onx = convert_sklearn(estimator, initial_types=initial_type)
        with path.open("wb") as f:
            f.write(onx.SerializeToString())
    elif isinstance(model.model, torch.nn.Module):
        classifier = model.model.eval()
        device = next(classifier.parameters()).device

        class DeploymentModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.classifier = classifier
                if hasattr(model, "scaler"):
                    self.register_buffer(
                        "mean",
                        torch.as_tensor(model.scaler.mean_, dtype=torch.float32, device=device),
                    )
                    self.register_buffer(
                        "scale",
                        torch.as_tensor(model.scaler.scale_, dtype=torch.float32, device=device),
                    )

            def forward(self, features):
                if hasattr(self, "mean"):
                    features = (features - self.mean) / self.scale
                logits = self.classifier(features)
                return torch.argmax(logits, dim=1)

        deployment_model = DeploymentModel().eval()
        dummy_input = torch.as_tensor(X_sample[:1], dtype=torch.float32, device=device)
        torch.onnx.export(
            deployment_model,
            dummy_input,
            str(path),
            input_names=["features"],
            output_names=["prediction"],
            dynamic_axes={"features": {0: "batch"}, "prediction": {0: "batch"}},
            opset_version=11,
        )
    else:
        raise TypeError(f"Unsupported model type: {type(model.model).__name__}")


def export_winner(
    best_model_name: str,
    best_model,
    validation_metrics: dict[str, float] | None = None,
) -> Path:
    """Write the already-trained winner as the audio-engine deployment artifact."""
    if best_model_name not in MODEL_CONFIGS:
        raise ValueError(f"No deployment configuration for {best_model_name}")

    output_path = DEPLOYMENT_DIR / "best_model.onnx"
    metadata_path = DEPLOYMENT_DIR / "model_metadata.json"
    input_dim = getattr(best_model, "input_dim", None)
    if input_dim is None:
        input_dim = best_model.model.n_features_in_
    sample_features = np.zeros((1, input_dim), dtype=np.float32)
    export_to_onnx(best_model, sample_features, output_path)
    metadata = {
        "model_name": best_model_name,
        "feature_mode": MODEL_CONFIGS[best_model_name]["feature_mode"],
        "input_dim": input_dim,
        "class_labels": {"0": "normal", "1": "abnormal"},
        "validation_metrics": validation_metrics or {},
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Exported deployment model: {output_path}")
    print(f"Exported deployment metadata: {metadata_path}")
    return output_path

def run_benchmarks(X, y):
    """
    Run the legacy single holdout benchmark and export its best model.

    Use run_cross_validation_benchmarks for patient-aware model comparison.
    """
    from sklearn.metrics import recall_score
    from sklearn.model_selection import train_test_split

    from models.custom_cnn import AudioCustomCNN
    from models.decision_tree import AudioDecisionTree
    from models.svm import AudioSVM
    from models.transfer_learning import AudioTransferLearning
    from models.transformer_cnn import AudioTransformerCNN

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment("audio_engine_benchmarking")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "DecisionTree": AudioDecisionTree(),
        "SVM": AudioSVM(),
        "CustomCNN": AudioCustomCNN(X.shape[1]),
        "TransferLearning": AudioTransferLearning(X.shape[1]),
        "TransformerCNN": AudioTransformerCNN(X.shape[1])
    }

    best_recall = -1
    best_model_name = None
    best_model_obj = None

    for name, model_obj in models.items():
        with mlflow.start_run(run_name=name):
            model_obj.train(X_train, y_train)
            preds = model_obj.predict(X_test)
            recall = recall_score(y_test, preds, pos_label=PATHOLOGICAL_CLASS)

            mlflow.log_metric("pathological_recall", recall)
            print(f"Model {name} - Pathological Recall: {recall:.4f}")

            if recall > best_recall:
                best_recall = recall
                best_model_name = name
                best_model_obj = model_obj

    print(f"Best Model: {best_model_name} with Recall: {best_recall:.4f}")

    # Export best model to ONNX
    export_path = DEPLOYMENT_DIR / "best_model.onnx"
    export_to_onnx(best_model_obj, X_test, export_path)
    print(f"Exported {best_model_name} to {export_path}")


def run_cross_validation_benchmarks(
    folds_dir: str | Path,
    cnn_epochs: int = 30,
    cnn_batch_size: int = 64,
    transformer_epochs: int = 10,
    transformer_batch_size: int = 128,
    include_transformer: bool = True,
) -> str:
    """Compare selected models on identical folds and return the highest-recall model."""
    tracking_uri = os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5000")
    from train_custom_cnn import train_only_custom_cnn
    from train_decision_tree import train_only_decision_tree
    from train_svm import train_only_svm
    if include_transformer:
        from train_transformer_cnn import train_only_transformer_cnn

    comparison_id = uuid4().hex
    previous_comparison_id = os.environ.get("MLFLOW_COMPARISON_ID")
    os.environ["MLFLOW_COMPARISON_ID"] = comparison_id

    print(f"Logging fold-aware comparisons to {tracking_uri}")
    try:
        trained_models = {
            "DecisionTree": train_only_decision_tree(folds_dir),
            "SVM": train_only_svm(folds_dir),
            "CustomCNN": train_only_custom_cnn(
                folds_dir,
                epochs=cnn_epochs,
                batch_size=cnn_batch_size,
            ),
        }
        if include_transformer:
            trained_models["TransformerCNN"] = train_only_transformer_cnn(
                folds_dir,
                epochs=transformer_epochs,
                batch_size=transformer_batch_size,
            )
    finally:
        if previous_comparison_id is None:
            os.environ.pop("MLFLOW_COMPARISON_ID", None)
        else:
            os.environ["MLFLOW_COMPARISON_ID"] = previous_comparison_id

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name("CardioAgent_Experiments")
    if experiment is None:
        raise RuntimeError("MLflow experiment CardioAgent_Experiments was not found.")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.comparison_id = '{comparison_id}'",
    )
    expected_models = {"DecisionTree", "SVM", "CustomCNN"}
    if include_transformer:
        expected_models.add("TransformerCNN")
    completed_runs = runs[runs["status"] == "FINISHED"] if not runs.empty else runs
    actual_models = (
        set(completed_runs["params.model"].dropna())
        if not completed_runs.empty and "params.model" in completed_runs
        else set()
    )
    missing_models = expected_models - actual_models
    if missing_models:
        raise RuntimeError(
            f"MLflow comparison {comparison_id} is missing completed runs for: "
            f"{', '.join(sorted(missing_models))}"
        )
    required_metrics = {
        "metrics.pathological_recall",
        "metrics.pathological_precision",
        "metrics.accuracy",
        "metrics.normal_recall",
    }
    missing_metrics = required_metrics - set(completed_runs.columns)
    if missing_metrics:
        raise RuntimeError(
            "MLflow comparison is missing metrics: "
            f"{', '.join(sorted(missing_metrics))}"
        )
    if completed_runs[list(required_metrics)].isna().any().any():
        raise RuntimeError(f"MLflow comparison {comparison_id} has incomplete metric values.")

    ranked_runs = completed_runs.sort_values(
        "metrics.pathological_recall",
        ascending=False,
    )
    print("\n--- Patient-grouped comparison (ranked by abnormal recall) ---")
    for _, run in ranked_runs.iterrows():
        print(
            f"{run['params.model']}: abnormal_recall={run['metrics.pathological_recall']:.4f}, "
            f"abnormal_precision={run['metrics.pathological_precision']:.4f}, "
            f"accuracy={run['metrics.accuracy']:.4f}, "
            f"normal_recall={run['metrics.normal_recall']:.4f}"
        )
    model_metrics = {
        str(run["params.model"]): {
            "accuracy": float(run["metrics.accuracy"]),
            "pathological_recall": float(run["metrics.pathological_recall"]),
            "pathological_precision": float(run["metrics.pathological_precision"]),
            "normal_recall": float(run["metrics.normal_recall"]),
        }
        for _, run in ranked_runs.iterrows()
    }
    comparison_figure = create_model_comparison_figure(model_metrics)
    with mlflow.start_run(run_name="Cross-validation comparison"):
        mlflow.set_tag("comparison_id", comparison_id)
        mlflow.set_tag("validation_method", "patient_grouped_cross_validation")
        mlflow.log_artifact(str(comparison_figure), artifact_path="figures")
    print(f"Saved model comparison figure: {comparison_figure}")

    best_run = ranked_runs.iloc[0]
    best_model = str(best_run["params.model"])
    print(f"\nBest algorithm by abnormal recall: {best_model}")
    winner_metrics = model_metrics[best_model]
    export_path = export_winner(
        best_model,
        trained_models[best_model],
        validation_metrics=winner_metrics,
    )
    best_run_id = str(best_run["run_id"])
    mlflow.log_artifact(
        str(export_path),
        artifact_path="deployment",
        run_id=best_run_id,
    )
    mlflow.log_artifact(
        str(DEPLOYMENT_DIR / "model_metadata.json"),
        artifact_path="deployment",
        run_id=best_run_id,
    )
    return best_model


if __name__ == "__main__":
    from train_decision_tree import DEFAULT_FOLDS_DIR

    parser = argparse.ArgumentParser(
        description=(
            "Compare DecisionTree, SVM, CustomCNN, and TransformerCNN "
            "on shared patient-aware folds."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_FOLDS_DIR)
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
    )
    parser.add_argument("--cnn-epochs", type=int, default=30)
    parser.add_argument("--cnn-batch-size", type=int, default=64)
    parser.add_argument("--transformer-epochs", type=int, default=10)
    parser.add_argument("--transformer-batch-size", type=int, default=128)
    parser.add_argument(
        "--skip-transformer",
        action="store_true",
        help="Compare DecisionTree, SVM, and CustomCNN without importing or training TransformerCNN.",
    )
    args = parser.parse_args()

    os.environ["MLFLOW_TRACKING_URI"] = args.tracking_uri
    best_model = run_cross_validation_benchmarks(
        args.dataset_dir,
        cnn_epochs=args.cnn_epochs,
        cnn_batch_size=args.cnn_batch_size,
        transformer_epochs=args.transformer_epochs,
        transformer_batch_size=args.transformer_batch_size,
        include_transformer=not args.skip_transformer,
    )
    print(f"Open http://localhost:5000 to inspect the MLflow comparison. Winner: {best_model}")
