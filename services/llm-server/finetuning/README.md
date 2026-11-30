# QLoRA fine-tuning

This pipeline fine-tunes a local instruction model for guideline-grounded
cardiology answers. It does not replace RAG; QLoRA improves instruction
following while retrieval supplies the evidence and citations.

## Dataset format

Use one JSON object per line. Supported formats:

```json
{"instruction":"How often should moderate AS be followed up?","context":"Moderate AS: echocardiography every 6 to 12 months.","output":"Echocardiography is recommended every 6 to 12 months [1]."}
```

Or explicit chat messages:

```json
{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
```

Place no copyrighted guideline text in committed datasets. Store clinical
datasets outside git and keep patient-identifiable information out.

## PubMedQA research baseline

The repository includes a preparation script for the MIT-declared PubMedQA
labeled dataset. It uses a pinned upstream revision and SHA-256 checks, removes
the official held-out test IDs, and keeps only records whose MeSH terms match
cardiovascular keywords:

```bash
python services/llm-server/finetuning/prepare_pubmedqa.py
```

The current filter produces 69 training examples from 500 official training
records. These are abstract-grounded yes/no/maybe research answers, not
ESC-guideline examples. This small filtered subset is useful only to verify the
QLoRA data/training pipeline; it is not clinically suitable or a substitute for
expert-verified guideline question, retrieved-excerpt, answer, and citation
examples. The notebook and script do not download or redistribute guideline
text.

## Train

Requires an NVIDIA GPU and enough VRAM for the selected base model.

```bash
python -m pip install -r services/llm-server/finetuning/requirements.txt
python services/llm-server/finetuning/train_qlora.py \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file /secure/path/train.jsonl \
  --eval-file /secure/path/eval.jsonl
```

The output in `cardio-qlora/` contains the LoRA adapter, not a deployable
standalone model.

## K-fold cross-validation

Use `--k-folds` to evaluate every example with no training/validation overlap.
Rows with `patient_id`, `subject_id`, `id`, `source`, or `domain` remain
together; otherwise each unique row becomes a group. Duplicate rows are
rejected before training.

```bash
python services/llm-server/finetuning/train_qlora.py \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file /secure/path/train.jsonl \
  --k-folds 5 \
  --seed 42 \
  --final-model \
  --output-dir services/llm-server/models/cardio-qlora
```

This creates `fold_1` through `fold_5`, writes `kfold_summary.json`, and
optionally creates `final/` using all rows after cross-validation. The
`--eval-file` option is not used together with `--k-folds`.

## Audio K-fold cross-validation

Create patient-aware folds for the PCG classifiers with:

```bash
python services/audio-engine/create_stratified_folds.py \
  --source-dir ourdataset/ourdataset/train \
  --output-dir ourdataset/five_folds \
  --n-splits 5 \
  --seed 42
```

`StratifiedGroupKFold` keeps all recordings from a patient in only one fold.
Preprocessing is fitted only inside each training fold.

## Merge and export

```bash
python services/llm-server/finetuning/export_merged.py \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter-dir services/llm-server/models/cardio-qlora \
  --output-dir services/llm-server/models/cardio-merged
```

Convert the merged model with llama.cpp:

```bash
python llama.cpp/convert_hf_to_gguf.py \
  services/llm-server/models/cardio-merged \
  --outfile   services/llm-server/models/cardio-1.5b-f16.gguf

llama.cpp/llama-quantize \
  services/llm-server/models/cardio-1.5b-f16.gguf \
  services/llm-server/models/cardio-1.5b-q4_k_m.gguf Q4_K_M
```

Set `LLM_MODEL_PATH=/models/cardio-1.5b-q4_k_m.gguf` in Docker Compose, then
rebuild `llm-server`. Evaluate retrieval and answers separately before
deployment.
