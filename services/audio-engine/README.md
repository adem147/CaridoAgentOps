# Audio model comparison

The comparison command evaluates the Decision Tree, RBF SVM, Custom CNN, and
Transformer CNN using the same five patient-grouped folds. It logs mean
accuracy, abnormal recall, normal recall, and model parameters to the
`CardioAgent_Experiments` MLflow experiment. The Transfer Learning prototype
is not included because it does not have a fold-aware training pipeline.
The command selects the highest mean abnormal recall as its primary criterion
and prints the other metrics alongside it. It then exports the selected
all-data model to `services/audio-engine/models/best_model.onnx` and writes
the feature configuration and validation metrics to `model_metadata.json`.
Both deployment files are also attached to the winning MLflow run.
TransformerCNN consumes the existing engineered feature vectors, not raw audio
waveforms; treat its result as an experimental baseline.

## Create the folds

The current labeled recordings are in `dataset/train`. Filenames begin with a
patient identifier followed by underscores; the fold generator groups by that
first filename token so recordings from a patient stay together.

From the repository root in PowerShell:

```powershell
python .\services\audio-engine\create_stratified_folds.py `
  --source-dir .\dataset\train `
  --output-dir .\ourdataset\five_folds `
  --n-splits 5 `
  --seed 42
```

The generated folds are ignored by Git and can be recreated from the source
recordings.

## Start MLflow

From the repository root:

```powershell
docker compose up -d --build mlflow-server
```

Open the MLflow UI at <http://localhost:5000>. The existing SQLite tracking
database and artifact directory are mounted into the container for persistence.

## Run the comparison in an isolated container

The audio-engine runtime image already includes the audio and ML dependencies.
Install MLflow in a disposable container, mount the repository, and run the
comparison against the MLflow service:

```powershell
docker run --rm --cpus=8 --network caridoagentops_default `
  -v "${PWD}:/workspace" `
  -w /workspace/services/audio-engine `
  caridoagentops-audio-engine `
  sh -c "pip install --no-cache-dir numpy==1.26.4 mlflow && python benchmark.py --dataset-dir /workspace/ourdataset/five_folds --tracking-uri http://mlflow-server:5000"
```

In the UI, open `CardioAgent_Experiments` and compare runs with the same
`comparison_id` using `accuracy`, `pathological_recall`, and `normal_recall`.
Runs record fold count, feature mode, and model-specific parameters.
