#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    AutoTokenizer,
    T5Tokenizer,
)

from prompts import build_instruction, BASE_PROMPTS  # uses your BASE_PROMPTS

BASE_DIR = Path(__file__).resolve().parents[1]
TRAINED_DIR = BASE_DIR / "trained_models"
DATASET_DIR = BASE_DIR / "initial_dataset"
TEST_CSV = DATASET_DIR / "test.csv"

MAX_INPUT_LENGTH = 128
MAX_TARGET_LENGTH = 128
BATCH_SIZE = 8

DEBUG = False


def dbg(msg: str, **kv):
    if not DEBUG:
        return
    if kv:
        extra = " " + json.dumps(kv, ensure_ascii=False)
    else:
        extra = ""
    print(f"[DEBUG] {msg}{extra}")


def load_env():
    load_dotenv()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model_type(model_name: str) -> str:
    name = model_name.lower()
    if any(x in name for x in ["t5", "flan", "bart", "mt5"]):
        return "seq2seq"
    if any(x in name for x in ["llama", "tinyllama", "mistral", "phi", "qwen"]):
        return "causal"
    return "seq2seq"


@dataclass
class TestExample:
    intent: str
    ref_date: str
    prompt: str
    target: str
    input_text: str


def load_test_dataset() -> List[TestExample]:
    if not TEST_CSV.exists():
        raise SystemExit(f"Test CSV not found: {TEST_CSV}")

    df = pd.read_csv(TEST_CSV)

    required_cols = {"intent", "ref_date", "prompt", "target_json"}
    missing = required_cols - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns in test.csv: {missing}")

    examples: List[TestExample] = []
    for _, row in df.iterrows():
        intent = str(row["intent"])
        ref_date = str(row["ref_date"])
        prompt = str(row["prompt"])
        target = str(row["target_json"])
        input_text = build_instruction(intent, prompt, ref_date)
        examples.append(
            TestExample(
                intent=intent,
                ref_date=ref_date,
                prompt=prompt,
                target=target,
                input_text=input_text,
            )
        )
    return examples


def discover_local_models() -> Dict[str, Path]:
    if not TRAINED_DIR.exists():
        return {}
    models = {}
    for p in sorted(TRAINED_DIR.iterdir()):
        if not p.is_dir():
            continue
        # Hugging Face models have config.json
        if (p / "config.json").exists():
            models[p.name] = p
    return models


def select_models(models: Dict[str, Path]) -> Dict[str, Path]:
    if not models:
        raise SystemExit("No local models found in trained_models/.")

    print("Available local models:")
    names = sorted(models.keys())
    for idx, name in enumerate(names, start=1):
        print(f"  {idx:2d}) {name}")
    print("  all) All models")

    raw = input("Select model number or 'all' [all]: ").strip().lower()
    if not raw or raw == "all":
        selected = {name: models[name] for name in names}
    else:
        try:
            idx = int(raw)
        except ValueError:
            raise SystemExit("Invalid selection.")
        if idx < 1 or idx > len(names):
            raise SystemExit("Invalid selection.")
        chosen = names[idx - 1]
        selected = {chosen: models[chosen]}

    return selected


def load_model_and_tokenizer(model_dir: Path):
    # try to infer original name from directory, fallback to dir name
    model_name = model_dir.name
    # use config.json if available (model_type detection only)
    try:
        with (model_dir / "config.json").open("r", encoding="utf-8") as f:
            cfg = json.load(f)
            model_name = cfg.get("_name_or_path", model_name)
    except Exception:
        pass

    model_type = get_model_type(model_name)

    if "t5-v1_1" in model_name:
        tokenizer = T5Tokenizer.from_pretrained(model_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)

    if tokenizer.pad_token_id is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if model_type == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_dir)

    return model, tokenizer, model_type, model_name


def try_parse_json(text: str) -> Any:
    t = text.strip()

    if t.startswith("```"):
        t = t.strip("`").strip()
        if t.lower().startswith("json"):
            t = t[4:].strip()

    try:
        return json.loads(t)
    except Exception:
        pass

    candidate = "{" + t.strip().strip(",") + "}"
    try:
        return json.loads(candidate)
    except Exception:
        dbg("Prediction JSON parse failed", prediction=text)
        return None


def _parse_gold_json(label_str: str) -> Any:
    s = str(label_str).strip()
    try:
        out = json.loads(s)
        if isinstance(out, dict):
            return out
        dbg("Gold parsed as non-dict JSON", label=label_str, parsed=out)
    except json.JSONDecodeError:
        pass

    candidate = "{" + s.strip().strip(",") + "}"
    try:
        out = json.loads(candidate)
        dbg("Recovered gold JSON from fragment", original=label_str, wrapped=candidate)
        return out
    except json.JSONDecodeError:
        dbg("Gold JSON could not be parsed at all", label=label_str)
        return None


def compute_exact_match(preds: List[str], labels: List[str]) -> float:
    if not preds:
        return 0.0
    correct = 0
    for p, l in zip(preds, labels):
        gold = _parse_gold_json(l)
        pred = try_parse_json(p)
        if isinstance(gold, dict) and isinstance(pred, dict):
            if gold == pred:
                correct += 1
        else:
            if p.strip() == str(l).strip():
                correct += 1
    return correct / len(preds)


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
        if not isinstance(gold, dict):
            continue
        pred = try_parse_json(p)
        if not isinstance(pred, dict):
            continue

        json_success += 1

        if "endpoint" in gold:
            if pred.get("endpoint") == gold.get("endpoint"):
                endpoint_correct += 1

        for k, v in gold.items():
            if k == "endpoint":
                continue
            field_total += 1
            if k in pred and pred[k] == v:
                field_correct += 1

    endpoint_acc = endpoint_correct / total
    field_acc = field_correct / field_total if field_total else 0.0
    json_rate = json_success / total

    return {
        "endpoint_accuracy": endpoint_acc,
        "field_accuracy": field_acc,
        "json_parse_rate": json_rate,
    }


def compute_intent_metrics(
    preds: List[str],
    labels: List[str],
    intents: List[str],
) -> Dict[str, Dict[str, float]]:
    by_intent: Dict[str, Dict[str, List[str]]] = {}
    for p, l, intent in zip(preds, labels, intents):
        d = by_intent.setdefault(intent, {"preds": [], "labels": []})
        d["preds"].append(p)
        d["labels"].append(l)

    out: Dict[str, Dict[str, float]] = {}
    for intent, pl in by_intent.items():
        ipreds = pl["preds"]
        ilabels = pl["labels"]
        exact = compute_exact_match(ipreds, ilabels)
        field_metrics = compute_field_metrics(ipreds, ilabels)
        out[intent] = {
            "exact_match": exact,
            "endpoint_accuracy": field_metrics["endpoint_accuracy"],
            "field_accuracy": field_metrics["field_accuracy"],
            "json_parse_rate": field_metrics["json_parse_rate"],
            "num_examples": float(len(ipreds)),
        }
    return out


def build_endpoint_confusion_plot(
    preds: List[str],
    labels: List[str],
    model_name: str,
    out_path: Path,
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

    if not gold_endpoints:
        return

    labels_sorted = sorted(set(gold_endpoints + pred_endpoints))
    cm = confusion_matrix(gold_endpoints, pred_endpoints, labels=labels_sorted)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_sorted)
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(f"Endpoint confusion – {model_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def export_intent_metrics_plot(intent_metrics: Dict[str, Dict[str, float]], out_path: Path, title: str):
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
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_inference_for_model(
    model_dir: Path,
    examples: List[TestExample],
    device: torch.device,
    report_root: Path,
) -> Dict[str, Any]:
    model, tokenizer, model_type, model_name = load_model_and_tokenizer(model_dir)
    model.to(device)

    inputs = [ex.input_text for ex in examples]
    labels = [ex.target for ex in examples]
    intents = [ex.intent for ex in examples]

    preds: List[str] = []

    start = time.time()
    for i in range(0, len(inputs), BATCH_SIZE):
        batch_texts = inputs[i : i + BATCH_SIZE]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_LENGTH,
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc.get("attention_mask"),
                max_length=MAX_INPUT_LENGTH + MAX_TARGET_LENGTH,
                num_beams=1,
            )

        batch_preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        preds.extend(batch_preds)
    end = time.time()

    avg_latency = (end - start) / len(inputs) if inputs else 0.0

    exact = compute_exact_match(preds, labels)
    field_metrics = compute_field_metrics(preds, labels)
    intent_metrics = compute_intent_metrics(preds, labels, intents)

    model_report_dir = report_root / model_dir.name
    model_report_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "model_dir": str(model_dir),
        "model_name": model_name,
        "model_type": model_type,
        "num_examples": len(inputs),
        "exact_match": exact,
        "endpoint_accuracy": field_metrics["endpoint_accuracy"],
        "field_accuracy": field_metrics["field_accuracy"],
        "json_parse_rate": field_metrics["json_parse_rate"],
        "avg_latency_seconds": avg_latency,
    }

    with (model_report_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with (model_report_dir / "intent_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(intent_metrics, f, indent=2)

    preds_path = model_report_dir / "predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as f:
        for i, (p, l, intent) in enumerate(zip(preds, labels, intents)):
            rec = {
                "index": i,
                "intent": intent,
                "pred_raw": p,
                "gold_raw": l,
                "pred_json": try_parse_json(p),
                "gold_json": _parse_gold_json(l),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    build_endpoint_confusion_plot(
        preds,
        labels,
        model_name=model_dir.name,
        out_path=model_report_dir / "confusion_matrix_endpoints.png",
    )
    export_intent_metrics_plot(
        intent_metrics,
        out_path=model_report_dir / "intent_metrics.png",
        title=f"Per-intent metrics – {model_dir.name}",
    )

    return metrics


def export_comparison_plot(all_metrics: Dict[str, Dict[str, Any]], report_root: Path):
    if not all_metrics:
        return

    names = sorted(all_metrics.keys())
    exacts = [all_metrics[n]["exact_match"] for n in names]
    endpoint_accs = [all_metrics[n]["endpoint_accuracy"] for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, exacts, width, label="exact_match")
    ax.bar(x + width / 2, endpoint_accs, width, label="endpoint_accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on test.csv")
    ax.legend()
    fig.tight_layout()
    fig.savefig(report_root / "comparison_overview.png", dpi=150)
    plt.close(fig)


# NEW: interactive prompt loop after tests
def interactive_prompt_loop(
    selected_models: Dict[str, Path],
    device: torch.device,
):
    if not selected_models:
        return

    model_names = sorted(selected_models.keys())

    # choose model for interactive loop
    if len(model_names) == 1:
        current_model_name = model_names[0]
        print(f"\n[INTERACTIVE] Using model: {current_model_name}")
    else:
        print("\n[INTERACTIVE] Choose a model for interactive testing:")
        for idx, name in enumerate(model_names, start=1):
            print(f"  {idx:2d}) {name}")
        raw = input("Model number: ").strip()
        try:
            idx = int(raw)
            if idx < 1 or idx > len(model_names):
                print("Invalid selection. Aborting interactive loop.")
                return
            current_model_name = model_names[idx - 1]
        except Exception:
            print("Invalid selection. Aborting interactive loop.")
            return

    # lazy load models
    loaded: Dict[str, Tuple[torch.nn.Module, Any, str, str]] = {}

    def get_loaded(name: str):
        if name in loaded:
            return loaded[name]
        model_dir = selected_models[name]
        model, tokenizer, model_type, model_orig_name = load_model_and_tokenizer(model_dir)
        model.to(device)
        model.eval()
        loaded[name] = (model, tokenizer, model_type, model_orig_name)
        return loaded[name]

    intents_available = sorted(BASE_PROMPTS.keys())
    print("\n[INTERACTIVE] Prompt loop.")
    print("Type 'q' as intent to exit, or 'switch' to change model.\n")
    print("Available intents:")
    for i in intents_available:
        print(f"  - {i}")

    while True:
        intent = input("\nIntent: ").strip()
        if not intent:
            continue
        if intent.lower() in {"q", "quit", "exit"}:
            print("Exiting interactive loop.")
            break
        if intent.lower() == "switch":
            if len(model_names) == 1:
                print("Only one model loaded; nothing to switch to.")
                continue
            print("Available models:")
            for idx, name in enumerate(model_names, start=1):
                print(f"  {idx:2d}) {name}")
            raw = input("New model number: ").strip()
            try:
                idx = int(raw)
                if idx < 1 or idx > len(model_names):
                    print("Invalid selection, staying on current model.")
                else:
                    current_model_name = model_names[idx - 1]
                    print(f"Switched to model: {current_model_name}")
            except Exception:
                print("Invalid selection, staying on current model.")
            continue

        if intent not in intents_available:
            print(f"Unknown intent '{intent}'. Valid intents: {', '.join(intents_available)}")
            continue

        user_prompt = input("User prompt: ").strip()
        if not user_prompt:
            print("Empty prompt, skipping.")
            continue

        ref_date_default = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        ref_date = input(f"Ref date [default {ref_date_default}]: ").strip() or ref_date_default

        full_instruction = build_instruction(intent, user_prompt, ref_date)
        print("\n[INSTRUCTION]")
        print(full_instruction)

        model, tokenizer, model_type, model_orig_name = get_loaded(current_model_name)

        start = time.time()
        enc = tokenizer(
            [full_instruction],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_LENGTH,
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc.get("attention_mask"),
                max_length=MAX_INPUT_LENGTH + MAX_TARGET_LENGTH,
                num_beams=1,
            )
        end = time.time()
        latency = end - start

        pred = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]
        parsed = try_parse_json(pred)

        print("\n[PREDICTION]")
        print(pred)
        print(f"\n[PARSED JSON]\n{json.dumps(parsed, indent=2, ensure_ascii=False) if parsed is not None else 'JSON parse failed.'}")
        print(f"\n[METADATA] model={current_model_name}, latency={latency:.4f}s")


def main():
    load_env()
    device = get_device()
    print(f"[INFO] Using device: {device}")

    examples = load_test_dataset()
    print(f"[INFO] Loaded {len(examples)} test examples from {TEST_CSV}")

    models = discover_local_models()
    selected = select_models(models)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_root = BASE_DIR / f"test_{ts}"
    report_root.mkdir(parents=True, exist_ok=True)

    all_metrics: Dict[str, Dict[str, Any]] = {}
    for name, path in selected.items():
        print(f"\n[INFO] Evaluating model: {name}")
        metrics = run_inference_for_model(path, examples, device, report_root)
        all_metrics[name] = metrics
        print(
            f"  Exact: {metrics['exact_match']:.3f}, "
            f"Endpoint: {metrics['endpoint_accuracy']:.3f}, "
            f"Field: {metrics['field_accuracy']:.3f}, "
            f"JSON_OK: {metrics['json_parse_rate']:.3f}, "
            f"Latency: {metrics['avg_latency_seconds']:.4f}s"
        )

    with (report_root / "comparison_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    export_comparison_plot(all_metrics, report_root)

    print(f"\n[INFO] Test report written to: {report_root}")

    # Interactive loop at the end
    interactive_prompt_loop(selected, device)


if __name__ == "__main__":
    main()