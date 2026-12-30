"""Conservative input checks for images unlike the casting training distribution."""
import json
from pathlib import Path

import numpy as np


def color_spread(image):
    rgb = np.asarray(image, dtype=np.float32)
    return float(np.mean(np.max(rgb, axis=-1) - np.min(rgb, axis=-1)) / 255.0)


def embedding_model(model):
    import tensorflow as tf
    return tf.keras.Model(model.inputs, model.get_layer("pool").output)


def normalize(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def nearest_distance(vectors, anchors):
    return np.maximum(0, 1 - np.max(normalize(vectors) @ anchors.T, axis=1))


def load_guard(directory):
    directory = Path(directory)
    config = json.loads((directory / "guard.json").read_text(encoding="utf-8"))
    from casting_project import image_hash
    if config.get("model_sha256") != image_hash(directory / "selected.keras"):
        raise ValueError("Input guard was calibrated for a different model.")
    with np.load(directory / "guard_anchors.npz") as data:
        anchors = data["anchors"]
    return config, anchors


def check_input(image, extractor, guard, anchors):
    vector = extractor(np.asarray(image, dtype=np.float32)[None], training=False).numpy()
    distance = float(nearest_distance(vector, anchors)[0])
    spread = color_spread(image)
    reasons = []
    if distance > guard["distance_limit"]:
        reasons.append("Image features differ from the reference castings.")
    if spread > guard["color_limit"]:
        reasons.append("Color differs from the mostly grayscale training images.")
    return reasons, {"distance": distance, "color_spread": spread}
