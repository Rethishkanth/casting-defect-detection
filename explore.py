"""Review training images and class counts without opening test images."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from casting_project import audit_near_duplicates, locate_data, records, split_training, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    root = locate_data(args.data)
    rows = records(root / "train")
    train, val, counts = split_training(root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counts["classes"] = {str(i): sum(r["label"] == i for r in rows) for i in (0, 1)}
    counts["split_sizes"] = {"train": len(train), "validation": len(val)}
    counts["near_duplicates"] = audit_near_duplicates(rows)
    write_json(out / "exploration.json", counts)
    sheet = Image.new("RGB", (800, 420), "white")
    draw = ImageDraw.Draw(sheet)
    for label in (0, 1):
        for j, row in enumerate([r for r in rows if r["label"] == label][:5]):
            with Image.open(row["path"]) as im:
                thumb = ImageOps.fit(im.convert("RGB"), (152, 170))
            x, y = 4 + j * 160, 4 + label * 210
            sheet.paste(thumb, (x, y))
            draw.text((x, y + 173), "OK" if label == 0 else "Defective", fill="black")
    sheet.save(out / "training_examples.png")
    pairs = counts["near_duplicates"]["examples"][:6]
    if pairs:
        pair_sheet = Image.new("RGB", (640, 210 * ((len(pairs) + 2) // 3)), "white")
        pair_draw = ImageDraw.Draw(pair_sheet)
        for i, pair in enumerate(pairs):
            x, y = (i % 3) * 212, (i // 3) * 210
            for j, key in enumerate(("a", "b")):
                with Image.open(pair[key]) as im:
                    thumb = ImageOps.fit(im.convert("RGB"), (100, 165))
                pair_sheet.paste(thumb, (x + j * 103, y))
            pair_draw.text((x, y + 170), f"dHash distance {pair['distance']}", fill="black")
        pair_sheet.save(out / "similarity_candidates.png")
    print({k: v for k, v in counts.items() if k != "near_duplicates"})
    print("Near-duplicate candidates in sample:", counts["near_duplicates"]["candidate_pairs"])


if __name__ == "__main__":
    main()
