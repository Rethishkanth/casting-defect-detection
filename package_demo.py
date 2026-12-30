"""Package the local demo for deployment after reviewing model licensing."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

files = ["app.py", "casting_project.py", "input_guard.py", "requirements.txt", ".streamlit/config.toml",
         "artifacts/selected.keras", "artifacts/selection.json",
         "artifacts/guard.json", "artifacts/guard_anchors.npz"]
for name in files:
    if not Path(name).is_file():
        raise SystemExit(f"Missing required file: {name}")
with ZipFile("artifacts/casting_demo.zip", "w", ZIP_DEFLATED) as archive:
    for name in files:
        archive.write(name)
print("Created artifacts/casting_demo.zip")
