"""Casting inspection training, evaluation and inference utilities."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = (224, 224)
SEED = 42
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
LABELS = {"ok_front": 0, "def_front": 1}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def locate_data(root):
    """Find the supplied train/test pair without assuming Kaggle mount names."""
    root = Path(root)
    candidates = [root] + [p.parent for p in root.rglob("train") if p.is_dir()]
    matches = sorted({p.resolve() for p in candidates
                      if (p / "train" / "ok_front").is_dir()
                      and (p / "train" / "def_front").is_dir()
                      and (p / "test" / "ok_front").is_dir()
                      and (p / "test" / "def_front").is_dir()})
    if len(matches) != 1:
        raise ValueError(f"Expected one train/test casting dataset under {root}; found {matches}")
    return matches[0]


def image_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dhash(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    return int.from_bytes(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), "big")


def records(folder):
    result = []
    for name, label in LABELS.items():
        for p in sorted((Path(folder) / name).rglob("*")):
            if p.is_file() and p.suffix.lower() in EXTENSIONS:
                result.append({"path": str(p), "label": label, "sha256": image_hash(p)})
    if not result or {r["label"] for r in result} != {0, 1}:
        raise ValueError(f"Both classes must contain images in {folder}")
    return result


def split_training(root, fraction=0.2, seed=SEED):
    """Deduplicate exact bytes before a reproducible stratified split."""
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1")
    rows = records(Path(root) / "train")
    unique = {}
    for r in rows:
        old = unique.get(r["sha256"])
        if old and old["label"] != r["label"]:
            raise ValueError("Identical image bytes have conflicting labels")
        unique.setdefault(r["sha256"], r)
    train, val = [], []
    rng = random.Random(seed)
    for label in (0, 1):
        group = [r for r in unique.values() if r["label"] == label]
        rng.shuffle(group)
        if len(group) < 2:
            raise ValueError("Need at least two unique images per class")
        n = max(1, min(len(group) - 1, round(len(group) * fraction)))
        val.extend(group[:n])
        train.extend(group[n:])
    return train, val, {"input": len(rows), "unique": len(unique),
                        "exact_duplicates_removed": len(rows) - len(unique)}


def audit_near_duplicates(rows, limit=30, distance=4):
    """Sample-based dHash candidates for manual review; not proof of duplication."""
    sample = random.Random(SEED).sample(rows, min(1500, len(rows)))
    hashes = [dhash(r["path"]) for r in sample]
    pairs = []
    count = 0
    for i, h in enumerate(hashes):
        for j in range(i):
            d = (h ^ hashes[j]).bit_count()
            if d <= distance:
                count += 1
                if len(pairs) < limit:
                    pairs.append({"a": sample[j]["path"], "b": sample[i]["path"], "distance": d})
    return {"sample_size": len(sample), "candidate_pairs": count, "examples": pairs}


def make_dataset(rows, training=False, batch=32):
    import tensorflow as tf
    paths = [r["path"] for r in rows]
    labels = np.asarray([r["label"] for r in rows], dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(rows), seed=SEED, reshuffle_each_iteration=True)

    def load(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(tf.cast(image, tf.float32), SIZE)
        return image, tf.reshape(label, [1])

    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def build_model(kind, pretrained=True):
    import tensorflow as tf
    k = tf.keras
    inputs = k.Input(shape=(*SIZE, 3))
    if kind == "baseline":
        x = k.layers.Rescaling(1 / 255.0)(inputs)
        for i, filters in enumerate((32, 64, 128)):
            x = k.layers.Conv2D(filters, 3, strides=2 if i == 0 else 1,
                                padding="same", activation="relu")(x)
            x = k.layers.MaxPooling2D()(x)
        x = k.layers.Conv2D(128, 3, padding="same", activation="relu", name="features")(x)
    elif kind == "mobilenet":
        x = k.layers.Rescaling(1 / 127.5, offset=-1, name="mobilenet_scale")(inputs)
        base = k.applications.MobileNetV2(input_shape=(*SIZE, 3), include_top=False,
                                          weights=("imagenet" if pretrained is True else pretrained) or None)
        base.trainable = False
        x = base(x, training=False)
    else:
        raise ValueError(kind)
    x = k.layers.GlobalAveragePooling2D(name="pool")(x)
    x = k.layers.Dropout(0.25, name="dropout")(x)
    outputs = k.layers.Dense(1, activation="sigmoid", name="defect")(x)
    return k.Model(inputs, outputs, name=kind)


def compile_model(model, lr):
    import tensorflow as tf
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                           tf.keras.metrics.AUC(name="auc")])


def metrics_at(labels, scores, threshold):
    y = np.asarray(labels, dtype=int).reshape(-1)
    s = np.asarray(scores).reshape(-1)
    pred = s >= threshold
    tn = int(np.sum((y == 0) & ~pred))
    fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & ~pred))
    tp = int(np.sum((y == 1) & pred))
    return {"confusion_matrix": [[tn, fp], [fn, tp]], "tn": tn, "fp": fp,
            "fn": fn, "tp": tp, "recall": tp / max(1, tp + fn),
            "precision": tp / max(1, tp + fp), "specificity": tn / max(1, tn + fp),
            "accuracy": (tp + tn) / max(1, len(y))}


def choose_threshold(labels, scores, min_recall=0.98):
    """Maximize specificity subject to the validation recall target."""
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if not len(scores) or not np.all(np.isfinite(scores)):
        raise ValueError("Scores must be finite and nonempty")
    candidates = np.unique(np.r_[0.0, scores])
    feasible = [(float(t), metrics_at(labels, scores, t)) for t in candidates]
    feasible = [(t, m) for t, m in feasible if m["recall"] >= min_recall]
    if not feasible:
        raise ValueError("Recall target cannot be reached")
    return max(feasible, key=lambda item: (item[1]["specificity"], item[0]))


def gradcam(model, image, kind):
    """Heatmap for the positive (defective) output on a single 0..255 image."""
    import tensorflow as tf
    x = tf.convert_to_tensor(np.asarray(image, dtype=np.float32)[None])
    if kind == "baseline":
        probe = tf.keras.Model(model.inputs, [model.get_layer("features").output, model.output])
        with tf.GradientTape() as tape:
            features, prediction = probe(x, training=False)
            score = prediction[:, 0]
        grads = tape.gradient(score, features)
    else:
        base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
        with tf.GradientTape() as tape:
            tape.watch(x)
            features = base(model.get_layer("mobilenet_scale")(x), training=False)
            tape.watch(features)
            h = model.get_layer("pool")(features)
            h = model.get_layer("dropout")(h, training=False)
            prediction = model.get_layer("defect")(h)
            score = prediction[:, 0]
        grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = tf.nn.relu(tf.reduce_sum(features[0] * weights, axis=-1))
    heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat))
    return heat.numpy()


def overlay(image, heat):
    from matplotlib import colormaps
    image = np.asarray(image, dtype=np.uint8)
    mask = np.asarray(Image.fromarray(np.uint8(np.clip(heat, 0, 1) * 255))
                      .resize((image.shape[1], image.shape[0]), Image.Resampling.BILINEAR)) / 255
    color = colormaps["jet"](mask)[..., :3] * 255
    alpha = 0.4 * mask[..., None]
    return np.uint8(np.clip(image * (1 - alpha) + color * alpha, 0, 255))
