"""Evaluate the frozen selection on the supplied test set once per run."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from casting_project import locate_data, make_dataset, metrics_at, records, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    out = Path(args.out)
    result_path = out / "test_results.json"
    if result_path.exists():
        raise SystemExit("Test results already exist. Read them instead of rerunning the test.")
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    test = records(locate_data(args.data) / "test")
    train_hashes = {r["sha256"] for r in split["train"] + split["validation"]}
    overlaps = sum(r["sha256"] in train_hashes for r in test)
    model = tf.keras.models.load_model(out / "selected.keras", compile=False)
    scores = model.predict(make_dataset(test), verbose=1).reshape(-1)
    labels = np.array([r["label"] for r in test])
    auc = tf.keras.metrics.AUC()
    auc.update_state(labels, scores)
    result = {"threshold": selection["threshold"], "n": len(test),
              "exact_train_validation_overlap": overlaps, "auc": float(auc.result()),
              **metrics_at(labels, scores, selection["threshold"])}
    write_json(result_path, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
