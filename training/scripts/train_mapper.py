#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, UTC
from pathlib import Path
from typing import Dict, List, Tuple

import boto3
from dotenv import load_dotenv
import numpy as np
import psycopg2
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Trainer,
    T5Tokenizer,
    EarlyStoppingCallback,  # NEW: early stopping
)

BASE_DIR = Path(__file__).resolve().parents[1]
TRAINED_DIR = BASE_DIR / "trained_models"

if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from prompts import build_instruction  # noqa: E402

MODEL_CHOICES: Dict[str, str] = {
    "1": "google/flan-t5-small",
    "2": "google/flan-t5-base",
    "3": "t5-small",
    "4": "t5-base",
    "5": "google/t5-v1_1-small",
    "6": "google/t5-v1_1-base",
    "7": "google/flan-t5-large",
    "8": "TinyLlama/TinyLlama-1.1B-Chat-v0.6",
}


def get_model_type(model_name: str) -> str:
    name = model_name.lower()
    if any(x in name for x in ["t5", "flan", "bart", "mt5"]):
        return "seq2seq"
    if any(x in name for x in ["llama", "tinyllama", "mistral", "phi", "qwen"]):
        return "causal"
    return "seq2seq"


DEBUG = False


def dbg(msg: str, **kv):
    if not DEBUG:
        return
    if not kv:
        print(f"[DEBUG] {msg}")
        return
    parts = " ".join(
        f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in kv.items()
    )
    print(f"[DEBUG] {msg} {parts}")


@dataclass
class TrainConfig:
    model_name: str
    num_train_epochs: float = 10.0
    learning_rate: float = 2e-5
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    seed: int = 42
    max_input_length: int = 128
    max_target_length: int = 128


def load_env():
    load_dotenv()


def get_pg_conn():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
    )


def fetch_dataset(conn) -> Tuple[List[str], List[str], List[str], List[str]]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT ref_date, intent, prompt, target FROM mapper_training ORDER BY id"
        )
        rows = cur.fetchall()

    if not rows:
        raise RuntimeError("No data found in mapper_training. Upload dataset first.")

    ref_dates: List[str] = []
    intents: List[str] = []
    prompts: List[str] = []
    targets: List[str] = []

    for ref_date, intent, prompt, target in rows:
        if hasattr(ref_date, "isoformat"):
            ref_dates.append(ref_date.isoformat(sep=" "))
        else:
            ref_dates.append(str(ref_date))

        intents.append(intent)
        prompts.append(prompt)
        try:
            parsed = json.loads(target) if isinstance(target, str) else target
            targets.append(
                json.dumps(parsed, separators=(",", ":"), sort_keys=True)
            )
        except Exception:
            targets.append(str(target))

    return ref_dates, intents, prompts, targets


def ask_model_name() -> str:
    print("Model choices:")
    for key, name in sorted(MODEL_CHOICES.items(), key=lambda kv: int(kv[0])):
        print(f"  {key}) {name}")
    raw = input("Select model number [1]: ").strip() or "1"
    model_name = MODEL_CHOICES.get(raw)
    if not model_name:
        raise SystemExit("Invalid model selection.")
    return model_name


def ask_float(prompt: str, default: float) -> float:
    raw = input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return default
    return float(raw)


def ask_int(prompt: str, default: int) -> int:
    raw = input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return default
    return int(raw)


def build_train_config() -> TrainConfig:
    model_name = ask_model_name()
    print("\nTraining hyperparameters (press Enter to accept defaults):")
    num_epochs = ask_float("Number of epochs", 10.0)  # CHANGED default down
    lr = ask_float("Learning rate", 2e-5)
    train_bs = ask_int("Train batch size per device", 8)
    eval_bs = ask_int("Eval batch size per device", 8)

    return TrainConfig(
        model_name=model_name,
        num_train_epochs=num_epochs,
        learning_rate=lr,
        per_device_train_batch_size=train_bs,
        per_device_eval_batch_size=eval_bs,
    )


def build_hf_dataset(
    wrapped_inputs: List[str],
    targets: List[str],
    cfg: TrainConfig,
    intents: List[str],
) -> DatasetDict:
    (
        train_inputs,
        eval_inputs,
        train_targets,
        eval_targets,
        train_intents,
        eval_intents,
    ) = train_test_split(
        wrapped_inputs,
        targets,
        intents,
        test_size=0.25,
        random_state=cfg.seed,
        shuffle=True,
    )

    train_ds = Dataset.from_dict(
        {
            "input_text": train_inputs,
            "target_text": train_targets,
            "intent": train_intents,
        }
    )
    eval_ds = Dataset.from_dict(
        {
            "input_text": eval_inputs,
            "target_text": eval_targets,
            "intent": eval_intents,
        }
    )
    return DatasetDict({"train": train_ds, "validation": eval_ds})


def tokenize_dataset_seq2seq(ds: DatasetDict, tokenizer, cfg: TrainConfig) -> DatasetDict:
    def preprocess(batch):
        model_inputs = tokenizer(
            batch["input_text"],
            max_length=cfg.max_input_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["target_text"],
            max_length=cfg.max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return ds.map(
        preprocess,
        batched=True,
        remove_columns=["input_text", "target_text"],
    )


def tokenize_dataset_causal(ds: DatasetDict, tokenizer, cfg: TrainConfig) -> DatasetDict:
    def preprocess(batch):
        merged = []
        for instr, tgt in zip(batch["input_text"], batch["target_text"]):
            merged.append(instr + "\n\nEXPECTED_JSON_OUTPUT:\n" + tgt)

        tokenized = tokenizer(
            merged,
            max_length=cfg.max_input_length + cfg.max_target_length,
            truncation=True,
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    return ds.map(
        preprocess,
        batched=True,
        remove_columns=["input_text", "target_text"],
    )


def try_parse_json(text: str):
    t = text.strip()

    if t.startswith("```"):
        t = t.strip("`").strip()
        if t.lower().startswith("json"):
            t = t[4:].strip()

    try:
        out = json.loads(t)
        return out
    except Exception:
        pass

    candidate = "{" + t.strip().strip(",") + "}"
    try:
        out = json.loads(candidate)
        return out
    except Exception:
        pass

    dbg("Prediction JSON parse failed", prediction=text)
    return None


def _parse_gold_json(label_str: str):
    s = label_str.strip()

    try:
        out = json.loads(s)
        if isinstance(out, dict):
            return out
        dbg("Gold parsed as non-dict JSON", label=label_str, parsed=out)
    except json.JSONDecodeError as e:
        dbg("Direct gold JSON parse failed", label=label_str, error=str(e))

    candidate = "{" + s.strip().strip(",") + "}"
    try:
        out = json.loads(candidate)
        dbg(
            "Recovered gold JSON from fragment",
            original=label_str,
            wrapped=candidate,
        )
        return out
    except json.JSONDecodeError as e:
        dbg(
            "Failed parsing wrapped gold JSON",
            wrapped=candidate,
            error=str(e),
        )

    dbg("Gold JSON could not be parsed at all", label=label_str)
    return None


def compute_exact_match(preds: List[str], labels: List[str]) -> float:
    if not preds:
        return 0.0

    total = len(preds)
    correct = 0

    for p, l in zip(preds, labels):
        gold = _parse_gold_json(l)
        pred = try_parse_json(p)

        if gold is not None and isinstance(gold, dict) and pred is not None and isinstance(pred, dict):
            if gold == pred:
                correct += 1
        else:
            if p.strip() == l.strip():
                correct += 1

    return correct / total


def compute_field_metrics(preds: List[str], labels: List[str]) -> Dict[str, float]:
    total = len(preds)
    if total == 0:
        return {"endpoint_accuracy": 0.0, "field_accuracy": 0.0, "json_parse_rate": 0.0}

    endpoint_correct = 0
    field_correct = 0
    field_total = 0
    json_success = 0

    for idx, (p, l) in enumerate(zip(preds, labels)):
        gold = _parse_gold_json(l)
        if gold is None or not isinstance(gold, dict):
            dbg("Skipping: gold label invalid JSON", index=idx, label=l)
            continue

        pred = try_parse_json(p)
        if pred is None or not isinstance(pred, dict):
            dbg("Skipping: prediction invalid JSON", index=idx, prediction=p)
            continue

        json_success += 1

        if "endpoint" in gold:
            if pred.get("endpoint") == gold.get("endpoint"):
                endpoint_correct += 1

        for k, v in gold.items():
            if k == "endpoint":
                continue

            field_total += 1

            if k not in pred:
                continue

            if pred[k] == v:
                field_correct += 1

    endpoint_acc = endpoint_correct / total
    field_acc = field_correct / field_total if field_total else 0.0
    json_rate = json_success / total

    return {
        "endpoint_accuracy": endpoint_acc,
        "field_accuracy": field_acc,
        "json_parse_rate": json_rate,
    }


def clean_label_ids(label_ids, pad_token_id: int):
    if isinstance(label_ids, tuple):
        label_ids = label_ids[0]
    arr = np.array(label_ids)
    arr[arr == -100] = pad_token_id
    return arr


def evaluate_metrics_seq2seq(
    trainer: Seq2SeqTrainer, ds_tokenized: Dataset, tokenizer, cfg: TrainConfig
) -> Tuple[float, Dict[str, float], List[Tuple[str, str]], List[str], List[str]]:
    outputs = trainer.predict(ds_tokenized)

    pred_ids = outputs.predictions
    if isinstance(pred_ids, tuple):
        pred_ids = pred_ids[0]
    if pred_ids.ndim == 3:
        pred_ids = np.argmax(pred_ids, axis=-1)

    pred_ids = np.clip(pred_ids, 0, tokenizer.vocab_size - 1)
    label_ids = outputs.label_ids

    label_ids_clean = clean_label_ids(label_ids, tokenizer.pad_token_id)

    preds = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    labels = tokenizer.batch_decode(label_ids_clean, skip_special_tokens=True)

    exact = compute_exact_match(preds, labels)
    field_metrics = compute_field_metrics(preds, labels)
    examples = [(p, l) for p, l in list(zip(preds, labels))[:5]]

    return exact, field_metrics, examples, preds, labels


def evaluate_metrics_causal(
    model,
    tokenizer,
    val_ds_raw: Dataset,
    cfg: TrainConfig,
) -> Tuple[float, Dict[str, float], List[Tuple[str, str]], List[str], List[str]]:
    import torch

    input_texts = val_ds_raw["input_text"]
    labels = val_ds_raw["target_text"]
    preds: List[str] = []

    model.eval()
    batch_size = cfg.per_device_eval_batch_size or 8

    for i in range(0, len(input_texts), batch_size):
        batch_texts = input_texts[i:i + batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.max_input_length,
        )

        enc = {k: v.to(model.device) for k, v in enc.items()}

        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc.get("attention_mask"),
                max_length=cfg.max_input_length + cfg.max_target_length,
                num_beams=1,
            )

        batch_preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        preds.extend(batch_preds)

    exact = compute_exact_match(preds, labels)
    field_metrics = compute_field_metrics(preds, labels)
    examples = [(p, l) for p, l in list(zip(preds, labels))[:5]]

    return exact, field_metrics, examples, preds, labels


def export_training_plots(trainer, report_dir: Path):
    log_history = trainer.state.log_history

    steps = []
    train_losses = []
    eval_steps = []
    eval_losses = []

    for entry in log_history:
        if "loss" in entry and "step" in entry:
            steps.append(entry["step"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry and "step" in entry:
            eval_steps.append(entry["step"])
            eval_losses.append(entry["eval_loss"])

    if steps:
        fig, ax = plt.subplots()
        ax.plot(steps, train_losses, label="train_loss")
        if eval_steps:
            ax.plot(eval_steps, eval_losses, label="eval_loss")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_title("Training / Evaluation Loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(report_dir / "loss_curves.png", dpi=150)
        plt.close(fig)


def build_endpoint_confusion_and_latency(
    preds: List[str],
    labels: List[str],
    val_ds_raw: Dataset,
    tokenizer,
    model,
    report_dir: Path,
):
    gold_endpoints = []
    pred_endpoints = []

    for p, l in zip(preds, labels):
        gold = _parse_gold_json(l)
        pred = try_parse_json(p)

        if not isinstance(gold, dict) or not isinstance(pred, dict):
            continue

        ge = gold.get("endpoint")
        pe = pred.get("endpoint")
        if ge is None or pe is None:
            continue

        gold_endpoints.append(ge)
        pred_endpoints.append(pe)

    if gold_endpoints:
        labels_sorted = sorted(set(gold_endpoints + pred_endpoints))
        cm = confusion_matrix(gold_endpoints, pred_endpoints, labels=labels_sorted)

        fig, ax = plt.subplots(figsize=(6, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_sorted)
        disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
        ax.set_title("Endpoint Confusion Matrix")
        fig.tight_layout()
        fig.savefig(report_dir / "confusion_matrix_endpoints.png", dpi=150)
        plt.close(fig)

    num_samples = min(32, len(val_ds_raw))
    if num_samples > 0:
        sample_texts = val_ds_raw[:num_samples]["input_text"]
        enc = tokenizer(
            sample_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        import torch

        enc = {k: v.to(model.device) for k, v in enc.items()}

        model.eval()
        with torch.no_grad():
            start = time.time()
            _ = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc.get("attention_mask"),
                max_length=256,
                num_beams=1,
            )
            end = time.time()

        avg_latency = (end - start) / num_samples
    else:
        avg_latency = None

    preds_path = report_dir / "predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as f:
        for i, (p, l) in enumerate(zip(preds, labels)):
            record = {
                "index": i,
                "pred_raw": p,
                "gold_raw": l,
                "pred_json": try_parse_json(p),
                "gold_json": _parse_gold_json(l),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "num_validation_examples": len(labels),
        "num_confusion_pairs": len(gold_endpoints),
        "avg_inference_latency_seconds": avg_latency,
    }
    with (report_dir / "evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def compute_intent_metrics(
    preds: List[str],
    labels: List[str],
    intents: List[str],
) -> Dict[str, Dict[str, float]]:
    by_intent: Dict[str, Dict[str, List[str]]] = {}
    for p, l, intent in zip(preds, labels, intents):
        if intent not in by_intent:
            by_intent[intent] = {"preds": [], "labels": []}
        by_intent[intent]["preds"].append(p)
        by_intent[intent]["labels"].append(l)

    metrics_by_intent: Dict[str, Dict[str, float]] = {}
    for intent, pl in by_intent.items():
        ipreds = pl["preds"]
        ilabels = pl["labels"]
        exact = compute_exact_match(ipreds, ilabels)
        field_metrics = compute_field_metrics(ipreds, ilabels)
        metrics_by_intent[intent] = {
            "exact_match": exact,
            "endpoint_accuracy": field_metrics["endpoint_accuracy"],
            "field_accuracy": field_metrics["field_accuracy"],
            "json_parse_rate": field_metrics["json_parse_rate"],
            "num_examples": float(len(ipreds)),
        }

    return metrics_by_intent


def export_intent_metrics_plot(intent_metrics: Dict[str, Dict[str, float]], report_dir: Path):
    if not intent_metrics:
        return

    intents = sorted(intent_metrics.keys())
    endpoint_accs = [intent_metrics[i]["endpoint_accuracy"] for i in intents]
    field_accs = [intent_metrics[i]["field_accuracy"] for i in intents]

    x = np.arange(len(intents))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, endpoint_accs, width, label="endpoint_accuracy")
    ax.bar(x + width / 2, field_accs, width, label="field_accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(intents, rotation=45, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("Per-intent accuracies")
    ax.legend()
    fig.tight_layout()
    fig.savefig(report_dir / "intent_metrics.png", dpi=150)
    plt.close(fig)


def upload_to_s3(local_dir: Path, run_name: str):
    bucket = os.getenv("SCW_S3_BUCKET")
    prefix = os.getenv("SCW_S3_PREFIX", "").rstrip("/")
    endpoint = os.getenv("SCW_S3_ENDPOINT")
    region = os.getenv("SCW_S3_REGION")
    access_key = os.getenv("SCW_S3_ACCESS_KEY")
    secret_key = os.getenv("SCW_S3_SECRET_KEY")

    if not bucket or not endpoint or not access_key or not secret_key:
        print("[WARN] S3 environment not fully configured, skipping upload.")
        return

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
    )

    base_key_prefix = f"{prefix}/{run_name}" if prefix else run_name
    print(f"[INFO] Uploading model to s3://{bucket}/{base_key_prefix}/")

    for root, _, files in os.walk(local_dir):
        root_path = Path(root)
        for f in files:
            full_path = root_path / f
            rel_path = full_path.relative_to(local_dir)
            key = f"{base_key_prefix}/{rel_path.as_posix()}"
            s3.upload_file(str(full_path), bucket, key)

    print("[OK] Upload complete.")


def main():
    load_env()
    cfg = build_train_config()
    model_type = get_model_type(cfg.model_name)

    print(f"\n[INFO] Config: {cfg}")
    print(f"[INFO] Detected model type: {model_type}")

    conn = get_pg_conn()
    try:
        ref_dates, intents, prompts, targets = fetch_dataset(conn)
    finally:
        conn.close()

    print(f"[INFO] Loaded {len(prompts)} examples from mapper_training")

    wrapped_inputs = [
        build_instruction(intent, prompt, ref_date)
        for ref_date, intent, prompt in zip(ref_dates, intents, prompts)
    ]

    ds = build_hf_dataset(wrapped_inputs, targets, cfg, intents)

    if "t5-v1_1" in cfg.model_name:
        tokenizer = T5Tokenizer.from_pretrained(cfg.model_name)
    else:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    if tokenizer.pad_token_id is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if model_type == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name)
        tokenized_ds = tokenize_dataset_seq2seq(ds, tokenizer, cfg)
    else:
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name)
        tokenized_ds = tokenize_dataset_causal(ds, tokenizer, cfg)

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    model_slug = cfg.model_name.split("/")[-1].replace("/", "_")
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_name = f"{model_slug}_{timestamp}"
    output_dir = TRAINED_DIR / run_name
    report_dir = output_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        weight_decay=cfg.weight_decay,
        num_train_epochs=cfg.num_train_epochs,
        predict_with_generate=True,
        logging_dir=str(output_dir) + "/logs",
        logging_strategy="steps",
        logging_steps=50,
        save_total_limit=2,
        seed=cfg.seed,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        generation_max_length=cfg.max_target_length,
        generation_num_beams=1,
        warmup_ratio=cfg.warmup_ratio,
    )

    if model_type == "seq2seq":
        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_ds["train"],
            eval_dataset=tokenized_ds["validation"],
            tokenizer=tokenizer,
            data_collator=data_collator,
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=2)
            ],
        )
    else:
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_ds["train"],
            eval_dataset=tokenized_ds["validation"],
            tokenizer=tokenizer,
            data_collator=data_collator,
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=2)
            ],
        )

    print("\n[INFO] Starting training...")
    start_time = time.time()
    train_result = trainer.train()
    end_time = time.time()
    training_time_sec = end_time - start_time

    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

    print("[INFO] Training finished. Evaluating on validation set...")

    if model_type == "seq2seq":
        exact, field_metrics, examples, preds, labels = evaluate_metrics_seq2seq(
            trainer, tokenized_ds["validation"], tokenizer, cfg
        )
    else:
        exact, field_metrics, examples, preds, labels = evaluate_metrics_causal(
            model, tokenizer, ds["validation"], cfg
        )

    export_training_plots(trainer, report_dir)
    build_endpoint_confusion_and_latency(
        preds,
        labels,
        ds["validation"],
        tokenizer,
        model,
        report_dir,
    )

    intent_vals = ds["validation"]["intent"]
    intent_metrics = compute_intent_metrics(preds, labels, intent_vals)
    with (report_dir / "intent_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(intent_metrics, f, indent=2)
    export_intent_metrics_plot(intent_metrics, report_dir)

    metrics = train_result.metrics
    metrics["training_time_seconds"] = training_time_sec
    metrics["validation_exact_match"] = exact
    metrics.update({f"validation_{k}": v for k, v in field_metrics.items()})
    with (report_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with (report_dir / "train_config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    print("\n========== TRAINING REPORT ==========")
    print(f"Model: {cfg.model_name} (type={model_type})")
    print(f"Run:   {run_name}")
    print(
        f"Epochs: {cfg.num_train_epochs}, "
        f"Train BS: {cfg.per_device_train_batch_size}, "
        f"Eval BS: {cfg.per_device_eval_batch_size}"
    )
    print(f"Training time: {training_time_sec:.1f} seconds")

    print("\n[METRICS]")
    print(f"  Validation exact JSON match: {exact:.3f}")
    print(
        f"  Endpoint accuracy: {field_metrics['endpoint_accuracy']:.3f}\n"
        f"  Field accuracy:    {field_metrics['field_accuracy']:.3f}\n"
        f"  JSON parse rate:   {field_metrics['json_parse_rate']:.3f}"
    )

    print("\n[SAMPLES]")
    for i, (pred, label) in enumerate(examples, start=1):
        print(f"  Example {i}:")
        print(f"    PRED: {pred}")
        print(f"    GOLD: {label}")

    print(f"\nArtifacts in: {report_dir}")
    print("  - metrics.json")
    print("  - train_config.json")
    print("  - loss_curves.png")
    print("  - confusion_matrix_endpoints.png (if any parsed)")
    print("  - predictions.jsonl")
    print("  - evaluation_summary.json")
    print("  - intent_metrics.json")
    print("  - intent_metrics.png")
    print("=====================================\n")

    choice = input("Upload this model to Scaleway S3? [y/N]: ").strip().lower()

    if choice == "y":
        upload_to_s3(output_dir, run_name)
    else:
        print("[INFO] Skipping upload; model only stored locally.")


if __name__ == "__main__":
    main()
