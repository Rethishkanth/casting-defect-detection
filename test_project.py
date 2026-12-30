import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from casting_project import choose_threshold, locate_data, metrics_at, split_training


class ProjectTests(unittest.TestCase):
    def test_metrics_and_threshold(self):
        y = [0, 0, 1, 1]
        scores = [0.1, 0.4, 0.6, 0.9]
        threshold, metrics = choose_threshold(y, scores, min_recall=1)
        self.assertEqual(threshold, 0.6)
        self.assertEqual(metrics["confusion_matrix"], [[2, 0], [0, 2]])
        self.assertEqual(metrics_at(y, scores, 0.8)["fn"], 1)

    def test_split_is_deterministic_and_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "test"):
                for label in ("ok_front", "def_front"):
                    folder = root / split / label
                    folder.mkdir(parents=True)
                    for i in range(5):
                        color = (i * 30, 10 if label == "ok_front" else 200, 0)
                        Image.new("RGB", (8, 8), color).save(folder / f"{i}.png")
            self.assertEqual(locate_data(root), root.resolve())
            train, val, counts = split_training(root)
            self.assertEqual((train, val, counts), split_training(root))
            self.assertFalse({r["sha256"] for r in train} & {r["sha256"] for r in val})
            self.assertEqual(len(val), 2)


if __name__ == "__main__":
    unittest.main()
