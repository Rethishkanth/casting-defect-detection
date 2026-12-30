"""Build a reference guard using training and validation images only."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

from casting_project import SEED, SIZE, image_hash, write_json
from input_guard import color_spread, embedding_model, nearest_distance, normalize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    out = Path(args.out)
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    anchors = []
    for label in (0, 1):
        group = [r for r in split["train"] if r["label"] == label]
        anchors.extend(rng.sample(group, min(256, len(group))))
    validation = rng.sample(split["validation"], min(400, len(split["validation"])))
    model = tf.keras.models.load_model(out / "selected.keras", compile=False)
    extractor = embedding_model(model)

    def extract(rows):
        vectors, colors = [], []
        for start in range(0, len(rows), 16):
            batch = []
            for row in rows[start:start + 16]:
                with Image.open(row["path"]) as im:
                    image = np.asarray(im.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR))
                batch.append(image)
                colors.append(color_spread(image))
            vectors.append(extractor(np.asarray(batch, dtype=np.float32), training=False).numpy())
        return np.concatenate(vectors), np.asarray(colors)

    reference, _ = extract(anchors)
    reference = normalize(reference)
    vectors, colors = extract(validation)
    distances = nearest_distance(vectors, reference)
    config = {"model_sha256": image_hash(out / "selected.keras"),
              "distance_limit": float(np.quantile(distances, 0.99)),
              "color_limit": max(0.002, float(np.quantile(colors, 0.995))),
              "anchor_count": len(anchors), "validation_count": len(validation),
              "validation_flag_rate": float(np.mean((distances > np.quantile(distances, 0.99)) |
                                          (colors > max(0.002, np.quantile(colors, 0.995)))))}
    np.savez_compressed(out / "guard_anchors.npz", anchors=reference)
    write_json(out / "guard.json", config)
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
