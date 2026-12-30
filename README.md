# Casting defect detection

Binary image classification for front-facing cast pump impellers. The project includes a Kaggle notebook, reproducible training and evaluation scripts, and a local Streamlit screening demo.

## Data

Source is [Casting Product Image Data by Ravirajsinh Dabhi](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product). The archive contains both an unsplit image folder and a supplied train/test split. This project uses only `casting_data/casting_data`, with `ok_front` as 0 and `def_front` as 1. Review the dataset terms before redistributing images or trained models.

## Run on Kaggle

1. Upload `casting_defect_detection.ipynb` to a new Kaggle notebook.
2. Add the dataset above as an input, enable GPU and Internet access, and run the cells in order.
3. Save a version with outputs. Download `artifacts/selected.keras` and `artifacts/selection.json` for the app. Keep the JSON reports with the experiment results.

The notebook embeds the project scripts. Regenerate it with `python make_notebook.py` after editing them.

## Run locally

Use Python 3.12 in a virtual environment. Extract the Kaggle archive under `data/`, then run from the project directory.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe explore.py --data data
.\.venv\Scripts\python.exe train.py --data data
.\.venv\Scripts\python.exe calibrate_guard.py
.\.venv\Scripts\python.exe evaluate.py --data data
.\.venv\Scripts\python.exe stress_test.py
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Training needs Internet access to fetch ImageNet weights. For offline use, pass `--weights path/to/mobilenetv2_no_top.h5`. CPU training can take a long time. The notebook is the recommended GPU path.

## Method

- Hash and deduplicate exact training images, then split by class into 80% training and 20% validation using seed 42. Inspect sampled dHash candidates for visually similar images.
- Compare a small CNN, a frozen MobileNetV2 head and a fine-tuned MobileNetV2. Select the checkpoint by validation AUC.
- Choose the threshold on validation data by maximizing specificity while targeting at least 98% defect recall. This target is a design choice and does not guarantee production recall.
- Evaluate the selected model and fixed threshold on the supplied test split. The report includes the confusion matrix, defect recall, precision and exact train/validation overlap count.
- Stress-test a fixed, class-balanced validation sample using blur, reduced brightness and rotation. Generate Grad-CAM overlays for one example per class.
- The app routes scores within 0.05 of the threshold to human review. Defective predictions also require inspection. Scores may be uncalibrated.
- The app also checks image embeddings against training references and color spread against validation images. Unfamiliar inputs and missing or stale guard files require human review. This heuristic can miss unfamiliar inputs or flag valid ones.

## Local experiment results

The local CPU run used 3 epochs for the baseline and frozen head, followed by 2 fine-tuning epochs. The Kaggle notebook defaults to 12 and 8 epochs.

| Model | Validation AUC |
| --- | ---: |
| Baseline CNN | 0.8527 |
| MobileNetV2 head | 0.9965 |
| Fine-tuned MobileNetV2 | 0.9998 |

The selected threshold was 0.7149. On the supplied 715-image test split, the confusion matrix was `[[262, 0], [8, 445]]` (rows are actual OK and defective). Defect recall was 98.23% and precision was 100%. **64 test images exactly matched training or validation images**, so these figures are optimistic and cannot establish independent generalization.

On a balanced 200-image validation sample, defect recall was 99% on original images, 93% with blur, 69% in reduced light, and 95% after rotation. These perturbations indicate particular sensitivity to lighting.

Machine-readable reports are in `reports/`. The trained model and local reports remain in `artifacts/`.

## Outputs and limits

Reports and models are written to `artifacts/`. The selected model and its input guard are included for running the app. Raw dataset images and other training artifacts are excluded from Git. Review the source dataset terms before redistributing the model. The test command prevents accidental repeat evaluation in the same output directory.

Image similarity can cause leakage even after exact deduplication. Physical-part and production-batch identifiers are unavailable, so independent part-level generalization cannot be established. Grad-CAM is a sensitivity map, and the model has not been validated for factory deployment. New cameras, lighting, materials and defect types may change performance.

## Publish

Push the source and notebook to a GitHub repository after reviewing dataset and model licensing. For a live Streamlit deployment, make `selected.keras` and `selection.json` available in the deployment's `artifacts/` directory through an authorized model storage or build process. Configure the app entry point as `app.py`. Add the resulting repository and demo URLs here after deployment.

Run `python package_demo.py` to create a local deployment ZIP containing the app, trained model and input guard. Review model and dataset terms before uploading it to any hosting service.

Run `python inspect_input.py path/to/image.png` to inspect a score and input guard diagnostics. The model was trained on casting defects and has not been validated for worn or chipped impellers. Collect representative labeled examples and evaluate a separate wear dataset before using it for that purpose.

## Tests

~~~powershell
.\.venv\Scripts\python.exe -m unittest -v test_project
~~~
