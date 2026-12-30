"""Regenerate the self-contained Kaggle notebook after editing the scripts."""
import json
from pathlib import Path

cells = []


def markdown(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.splitlines(keepends=True)})


markdown("""# Casting defect detection
Add [Casting Product Image Data](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) as an input. Enable a GPU and Internet access for ImageNet weights. Run the cells in order. The supplied test folder stays out of model selection.
""")
code("""import os, sys, subprocess
from pathlib import Path
import tensorflow as tf
print("TensorFlow", tf.__version__, "GPUs", tf.config.list_physical_devices("GPU"))
os.chdir("/kaggle/working")
""")
markdown("## Project files\nThe following cells write the same scripts used by the local app and training workflow.")
for name in ("casting_project.py", "input_guard.py", "calibrate_guard.py", "explore.py", "train.py", "evaluate.py", "stress_test.py", "app.py"):
    code("%%writefile " + name + "\n" + Path(name).read_text(encoding="utf-8"))
code("Path('.streamlit').mkdir(exist_ok=True)\nPath('.streamlit/config.toml').write_text("
     + repr(Path(".streamlit/config.toml").read_text(encoding="utf-8")) + ", encoding='utf-8')")
code("""def run(*args):
    subprocess.run([sys.executable, "-u", *args], check=True)

DATA = "/kaggle/input"
OUT = "artifacts"
""")
markdown("## Explore\nReview class counts, example images and sampled perceptual-hash candidates. Similar images may still cross splits because physical-part IDs are unavailable.")
code("""from IPython.display import display, Image
run("explore.py", "--data", DATA, "--out", OUT)
display(Image(filename=f"{OUT}/training_examples.png"))
display(Image(filename=f"{OUT}/similarity_candidates.png"))
""")
markdown("""## Train and compare
Train a small CNN and a frozen MobileNetV2 head, then fine-tune the last 30 backbone layers while keeping batch normalization frozen. Select by validation AUC. The threshold maximizes specificity while targeting at least 98% validation recall.
""")
code("""run("train.py", "--data", DATA, "--out", OUT)
run("calibrate_guard.py", "--out", OUT)
print(Path(OUT, "selection.json").read_text())
""")
markdown("## Final test\nRun once after freezing the model and threshold. Keep the reported result and do not tune against it.")
code("""run("evaluate.py", "--data", DATA, "--out", OUT)
print(Path(OUT, "test_results.json").read_text())
""")
markdown("## Explain and stress-test\nPerturb a fixed validation sample with blur, low light and rotation. Grad-CAM is a sensitivity visualization and cannot establish defect localization.")
code("""run("stress_test.py", "--out", OUT)
for label in (0, 1):
    display(Image(filename=f"{OUT}/gradcam_label_{label}.png"))
""")
markdown("""## Export
Save a notebook version with outputs. Download `artifacts/selected.keras` and `artifacts/selection.json` for the Streamlit app. The scripts and reports are in the working directory. Review dataset licensing before redistributing images or models.
""")
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}
for i, cell in enumerate(cells):
    cell["id"] = f"cell-{i:03d}"
Path("casting_defect_detection.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
