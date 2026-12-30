"""Inspect an image's model score and input guard without changing the model."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

from casting_project import SIZE
from input_guard import check_input, embedding_model, load_guard

parser = argparse.ArgumentParser()
parser.add_argument("image")
parser.add_argument("--artifacts", default="artifacts")
args = parser.parse_args()
out = Path(args.artifacts)
config = json.loads((out / "selection.json").read_text(encoding="utf-8"))
model = tf.keras.models.load_model(out / "selected.keras", compile=False)
with Image.open(args.image) as im:
    image = np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize(SIZE, Image.Resampling.BILINEAR))
score = float(model(image[None].astype(np.float32), training=False).numpy()[0, 0])
guard, anchors = load_guard(out)
warnings, diagnostics = check_input(image, embedding_model(model), guard, anchors)
print(json.dumps({"defect_score": score, "threshold": config["threshold"],
                  "guard_warnings": warnings, **diagnostics}, indent=2))
