"""Train a cardiology instruction-tuned GGUF-ready base model with QLoRA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer
try:
    from .kfold import split_rows, write_fold_files
except ImportError:
    from kfold import split_rows, write_fold_files


def load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "messages" not in row and not {"instruction", "output"} <= row.keys():
                raise ValueError(
                    f"{path}:{line_number} must contain either 'messages' "
                    "or 'instruction' and 'output'"
                )
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} contains no training rows")
    return rows


def format_row(row: dict, tokenizer) -> dict:
    if "messages" in row:
        messages = row["messages"]
        return {
            "text": tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        }

    instruction = str(row["instruction"]).strip()
    context = str(row.get("context", "")).strip()
    output = str(row["output"]).strip()
    user = f"{instruction}\n\nContext:\n{context}" if context else instruction
    messages = [
        {
            "role": "system",
            "content": (
                "You are CardioAgent, a cardiology decision-support assistant. "
                "Answer only from the provided guideline context."
            ),
        },
        {"role": "user", "content": user},
        {"role": "assistant", "content": output},
    ]
    return {
        "text": tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--eval-file", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("services/llm-server/models/cardio-qlora"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--k-folds",
        type=int,
        default=1,
        help="Run deterministic cross-validation with N folds (1 disables K-fold).",
    )
    parser.add_argument(
        "--final-model",
        action="store_true",
        help="After cross-validation, train one adapter on all rows.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA training requires CUDA; no supported GPU was detected")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_rows(args.train_file)
    if args.k_folds > 1:
        if args.eval_file:
            raise ValueError("--eval-file cannot be combined with --k-folds")
        folds = split_rows(train_rows, args.k_folds, args.seed)
        fold_results: list[dict] = []
        with TemporaryDirectory(prefix="cardio-qlora-folds-") as temporary:
            fold_files = write_fold_files(train_rows, folds, Path(temporary))
            for fold_index, (fold_train, fold_eval) in enumerate(fold_files, start=1):
                fold_output = args.output_dir / f"fold_{fold_index}"
                result = train_fold(args, tokenizer, fold_train, fold_eval, fold_output)
                fold_results.append({"fold": fold_index, **result})

        if args.final_model:
            train_fold(
                args,
                tokenizer,
                args.train_file,
                args.eval_file,
                args.output_dir / "final",
            )

        summary = {
            "k": args.k_folds,
            "seed": args.seed,
            "rows": len(train_rows),
            "fold_output": str(args.output_dir),
            "final_model": args.final_model,
            "fold_results": fold_results,
        }
        summary_path = args.output_dir / "kfold_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return

    train_fold(args, tokenizer, args.train_file, args.eval_file, args.output_dir)


def train_fold(
    args,
    tokenizer,
    train_file: Path,
    eval_file: Path | None,
    output_dir: Path,
) -> dict:
    train_dataset = load_dataset(
        "json",
        data_files={"train": str(train_file)},
        split="train",
    )
    train_dataset = train_dataset.map(
        lambda row: format_row(row, tokenizer),
        remove_columns=train_dataset.column_names,
    )

    eval_dataset = None
    if eval_file:
        load_rows(eval_file)
        eval_dataset = load_dataset(
            "json",
            data_files={"eval": str(eval_file)},
            split="eval",
        )
        eval_dataset = eval_dataset.map(
            lambda row: format_row(row, tokenizer),
            remove_columns=eval_dataset.column_names,
        )

    compute_dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quantization,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules="all-linear",
        ),
    )
    model.print_trainable_parameters()

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=SFTConfig(
            output_dir=str(output_dir),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            learning_rate=args.learning_rate,
            max_seq_length=args.max_seq_length,
            dataset_text_field="text",
            packing=False,
            logging_steps=10,
            save_strategy="epoch",
            eval_strategy="epoch" if eval_dataset is not None else "no",
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            report_to="none",
            seed=args.seed,
        ),
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"QLoRA adapter saved to: {output_dir}")
    eval_losses = [
        entry["eval_loss"]
        for entry in trainer.state.log_history
        if "eval_loss" in entry
    ]
    return {
        "eval_loss": float(eval_losses[-1]) if eval_losses else None,
        "train_loss": float(trainer.state.log_history[-1].get("loss", 0.0))
        if trainer.state.log_history
        else None,
        "output_dir": str(output_dir),
    }


if __name__ == "__main__":
    main()
