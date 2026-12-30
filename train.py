"""Train and select models on validation data only."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from casting_project import (SEED, audit_near_duplicates, build_model, choose_threshold,
                             compile_model, locate_data, make_dataset, split_training, write_json)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fine-epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--weights", default="imagenet", help="ImageNet or local MobileNetV2 no-top weights")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "test_results.json").exists():
        raise SystemExit("This run already has test results. Use a new output directory for a new experiment.")
    tf.keras.utils.set_random_seed(SEED)
    root = locate_data(args.data)
    train, val, counts = split_training(root)
    write_json(out / "split.json", {"seed": SEED, "train": train, "validation": val, "counts": counts})
    write_json(out / "near_duplicates.json", audit_near_duplicates(train + val))
    training = make_dataset(train, True, args.batch)
    validation = make_dataset(val, False, args.batch)
    labels = np.array([r["label"] for r in val])
    candidates = {}

    def fit_stage(model, name, epochs, lr):
        compile_model(model, lr)
        checkpoint = out / f"{name}.keras"
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5),
        ]
        history = model.fit(training, validation_data=validation, epochs=epochs, callbacks=callbacks, verbose=2)
        write_json(out / f"{name}_history.json",
                   {k: [float(v) for v in values] for k, values in history.history.items()})
        best = tf.keras.models.load_model(checkpoint, compile=False)
        scores = best.predict(validation, verbose=0).reshape(-1)
        auc = tf.keras.metrics.AUC()
        auc.update_state(labels, scores)
        candidates[name] = {"auc": float(auc.result()), "path": str(checkpoint.name), "scores": scores}
        return best

    fit_stage(build_model("baseline"), "baseline", args.epochs, 1e-3)
    mobile = fit_stage(build_model("mobilenet", args.weights), "mobilenet_head", args.epochs, 1e-3)
    base = next(layer for layer in mobile.layers if isinstance(layer, tf.keras.Model))
    base.trainable = True
    for layer in base.layers:
        layer.trainable = False
    for layer in base.layers[-30:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
    fit_stage(mobile, "mobilenet_finetuned", args.fine_epochs, 1e-5)
    winner = max(candidates, key=lambda name: candidates[name]["auc"])
    threshold, metrics = choose_threshold(labels, candidates[winner]["scores"])
    kind = "baseline" if winner == "baseline" else "mobilenet"
    selected = tf.keras.models.load_model(out / candidates[winner]["path"], compile=False)
    selected.save(out / "selected.keras")
    write_json(out / "selection.json", {
        "winner": winner, "kind": kind, "threshold": threshold, "review_margin": 0.05,
        "minimum_validation_recall": 0.98, "validation_metrics": metrics,
        "validation_auc": {k: v["auc"] for k, v in candidates.items()},
        "selection_rule": "Highest validation AUC; threshold maximizes specificity at recall >= 0.98",
    })
    print((out / "selection.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
