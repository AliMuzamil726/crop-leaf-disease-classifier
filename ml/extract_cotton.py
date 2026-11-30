"""Extract cotton images from the Project-AgML parquet into data/cotton_raw/.

Source: Project-AgML/cotton_leaf_disease_classification (CC-BY-NC-4.0),
raw config, 1,373 images, 5 classes:
  0 Alternaria_Leaf (173), 1 Bacterial_Blight (218), 2 Fusarium_Wilt (337),
  3 Healthy_Leaf (333), 4 Verticillium_Wilt (312).
The augmented config (4,963 images) is NOT used: it is augmented copies of
the same raw images, so using it would leak test images into training.

Output: data/cotton_raw/Cotton___<Label>/NNNN.jpg (RGB JPEG, quality 90),
plus ml/cotton_info.json with counts. Order is the parquet row order
(deterministic); the v4-cotton prep script shuffles with seed 42.

Usage:
    python ml/extract_cotton.py
"""
import io
import json
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET = Path.home() / "workspace" / "cotton-tmp" / "cotton_raw.parquet"
OUT_DIR = PROJECT_ROOT / "data" / "cotton_raw"

LABELS = {
    0: "Cotton___Alternaria_Leaf",
    1: "Cotton___Bacterial_Blight",
    2: "Cotton___Fusarium_Wilt",
    3: "Cotton___Healthy_Leaf",
    4: "Cotton___Verticillium_Wilt",
}


def main():
    import pyarrow.parquet as pq

    table = pq.read_table(PARQUET)
    print(f"parquet rows: {table.num_rows}")
    counts = {label: 0 for label in LABELS.values()}
    for i in range(table.num_rows):
        row = table.slice(i, 1).to_pylist()[0]
        label = LABELS[int(row["label"])]
        img_bytes = row["image"]["bytes"]
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        out = OUT_DIR / label
        out.mkdir(parents=True, exist_ok=True)
        img.save(out / f"{counts[label]:04d}.jpg", quality=90)
        counts[label] += 1
    total = sum(counts.values())
    info = {
        "source": "Project-AgML/cotton_leaf_disease_classification (CC-BY-NC-4.0), raw config",
        "num_images": total,
        "per_class": counts,
        "labels": sorted(counts),
        "note": "Augmented config (4,963 imgs) NOT used — augmented copies of the same raw images.",
    }
    (PROJECT_ROOT / "ml" / "cotton_info.json").write_text(json.dumps(info, indent=2))
    print(f"Done: {total} images -> {OUT_DIR}")
    for label in sorted(counts):
        print(f"  {label}: {counts[label]}")


if __name__ == "__main__":
    main()
