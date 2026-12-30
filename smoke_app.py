"""Exercise the upload prediction path using a validation image."""
import json
import argparse
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

parser = argparse.ArgumentParser()
parser.add_argument("--image")
parser.add_argument("--expect-review", action="store_true")
args = parser.parse_args()
if args.image:
    image_path = Path(args.image)
else:
    split = json.loads(Path("artifacts/split.json").read_text(encoding="utf-8"))
    image_path = Path(split["validation"][0]["path"])
with image_path.open("rb") as image:
    with patch("streamlit.file_uploader", return_value=image):
        app = AppTest.from_file("app.py", default_timeout=120).run()
        if app.exception:
            raise RuntimeError(str(app.exception))
        assert any(x.label == "Defect score" for x in app.metric)
        if args.expect_review:
            assert any("Human review" in x.value for x in app.markdown)
            assert len(app.warning) > 0
        print("Upload prediction and heatmap completed.")
