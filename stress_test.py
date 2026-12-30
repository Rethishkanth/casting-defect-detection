"""Inspect Grad-CAM and image perturbations on validation data."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import tensorflow as tf

from casting_project import SIZE, SEED, gradcam, metrics_at, overlay, write_json


def transform(image, mode):
    if mode == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=2))
    if mode == "low_light":
        return ImageEnhance.Brightness(image).enhance(0.45)
    if mode == "rotation":
        return image.rotate(20, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    out = Path(args.out)
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    rows = []
    for label in (0, 1):
        group = [r for r in split["validation"] if r["label"] == label]
        rows.extend(rng.sample(group, min(100, len(group))))
    model = tf.keras.models.load_model(out / "selected.keras", compile=False)
    labels = [r["label"] for r in rows]
    results = {}
    for mode in ("original", "blur", "low_light", "rotation"):
        images = []
        for r in rows:
            with Image.open(r["path"]) as im:
                images.append(np.asarray(transform(im.convert("RGB").resize(SIZE), mode)))
        scores = model.predict(np.asarray(images, dtype=np.float32), verbose=0).reshape(-1)
        results[mode] = metrics_at(labels, scores, selection["threshold"])
    write_json(out / "stress_results.json", {"sample_size": len(rows),
               "split": "validation", "results": results})
    for label in (0, 1):
        row = next(r for r in rows if r["label"] == label)
        with Image.open(row["path"]) as im:
            image = np.asarray(im.convert("RGB").resize(SIZE))
        heat = gradcam(model, image, selection["kind"])
        Image.fromarray(overlay(image, heat)).save(out / f"gradcam_label_{label}.png")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
