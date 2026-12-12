"""Audit archived evaluation metrics and memberships without retraining.

Run from any directory: python scripts/validate_results.py
Optionally pass --results-dir path/to/a/new/run.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

MODELS = ["Naive Bayes", "Logistic Regression", "DistilBERT"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, message):
    require(np.isclose(float(a), float(b), rtol=1e-8, atol=1e-10), message)


def validate(root):
    cfg = json.loads((root / "experiment_settings.json").read_text(encoding="utf-8"))
    labels = list(range(len(cfg["class_names"])))
    expected = {
        "train": (cfg["n_train"], cfg["per_class"]["train_per_class"], "train"),
        "validation": (cfg["n_validation"], cfg["per_class"]["val_per_class"], "train"),
        "test": (cfg["n_test"], cfg["per_class"]["test_per_class"], "test"),
    }
    split = pd.read_csv(root / "split_indices.csv")
    counts = pd.read_csv(root / "class_counts.csv", index_col=0)
    require(list(counts.index) == cfg["class_names"], "Class names differ")
    require(set(split.partition) == set(expected), "Unexpected partitions")
    require(not split.duplicated(["source_split", "row_index"]).any(), "Repeated source row")
    for part, (total, each, source) in expected.items():
        rows = split[split.partition == part]
        require(len(rows) == total, f"{part}: unexpected size")
        require(set(rows.source_split) == {source}, f"{part}: incorrect source")
        require(rows.row_index.between(0, 119999 if source == "train" else 7599).all(), f"{part}: ID outside AG News source")
        require(rows.label.value_counts().to_dict() == dict.fromkeys(labels, each), f"{part}: class imbalance")
        require((counts[part.capitalize()] == each).all(), f"{part}: exported counts differ")
    pred = pd.read_csv(root / "test_predictions.csv")
    require(len(pred) == cfg["n_test"], "Wrong prediction count")
    require(pred.source_test_row.is_unique, "Duplicate prediction ID")
    recorded = split[split.partition == "test"].set_index("row_index")["label"].sort_index()
    actual = pred.set_index("source_test_row")["true_label"].sort_index()
    require(recorded.index.equals(actual.index) and np.array_equal(recorded.to_numpy(), actual.to_numpy()), "Test IDs or true labels differ")
    summary = pd.read_csv(root / "experiment_results.csv").set_index("model")
    detail = pd.read_csv(root / "per_class_results.csv").set_index(["model", "class"])
    require(summary.index.is_unique and set(summary.index) == set(MODELS), "Unexpected model summary")
    require(detail.index.is_unique and len(detail) == len(MODELS) * len(labels), "Unexpected class records")
    require((summary[["train_validation_seconds", "test_prediction_seconds"]] >= 0).all().all(), "Negative timing")
    for name in MODELS:
        y, px = pred.true_label, pred[name]
        require(px.isin(labels).all(), f"{name}: invalid predicted label")
        acc = accuracy_score(y, px)
        f1 = f1_score(y, px, average="macro", labels=labels, zero_division=0)
        close(acc, summary.loc[name, "test_accuracy"], f"{name}: accuracy mismatch")
        close(f1, summary.loc[name, "test_macro_f1"], f"{name}: macro F1 mismatch")
        report = classification_report(y, px, labels=labels, target_names=cfg["class_names"], output_dict=True, zero_division=0)
        for cls in cfg["class_names"]:
            for key in ("precision", "recall", "f1-score", "support"):
                close(report[cls][key], detail.loc[(name, cls), key], f"{name}, {cls}: {key} mismatch")
        print(f"{name}: accuracy={acc:.4f}, macro F1={f1:.4f} (verified)")
    hist = pd.read_csv(root / "transformer_training_history.csv")
    require(hist.epoch.tolist() == list(range(1, cfg["transformer_epochs"] + 1)), "Incorrect history epochs")
    best = hist.loc[hist.validation_macro_f1.idxmax()]
    row = summary.loc["DistilBERT"]
    close(best.epoch, row.selected_epoch, "Wrong selected epoch")
    close(best.validation_accuracy, row.validation_accuracy, "Transformer validation accuracy mismatch")
    close(best.validation_macro_f1, row.validation_macro_f1, "Transformer validation F1 mismatch")
    print("PASS: split IDs, class balance, test labels, all test scores and checkpoint selection.")
    print("Scope: exported evidence only; raw-text deduplication, retraining and timing are not verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "Results")
    validate(parser.parse_args().results_dir)
