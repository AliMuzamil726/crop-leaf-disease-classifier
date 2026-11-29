"""Verify candidate Hugging Face datasets for cotton/rice/wheat/maize
without downloading image data (metadata + label lists only).

Usage: python scripts/verify_datasets.py
"""
import json

from datasets import get_dataset_config_names, load_dataset_builder
from huggingface_hub import HfApi

CANDIDATES = [
    "ipartzix/Crop_Disease_Image_Dataset",
    "ttkqwe123/leaf_disease_detection",
    "tirtho149/SAGE-sample",
    "mohanty/PlantVillage",
    "Project-AgML/rice_leaf_bacterial_fungal",
    "Project-AgML/Dhan-Shomadhan_rice_leaf_disease_classification",
    "minhhungg/rice-disease-dataset",
    "Saon110/bd-crop-vegetable-plant-disease-dataset",
    "Rahul5505/Crop_Disease_Images",
]

api = HfApi()
results = {}
for repo in CANDIDATES:
    entry = {"repo": repo}
    try:
        info = api.dataset_info(repo)
        entry["downloads_last_month"] = info.downloads
        entry["likes"] = info.likes
        entry["gated"] = info.gated
        entry["siblings"] = len(info.siblings or [])
    except Exception as e:  # noqa: BLE001
        entry["hub_error"] = str(e)[:200]
    try:
        configs = get_dataset_config_names(repo)
        entry["configs"] = configs
        for cfg in configs[:3]:
            builder = load_dataset_builder(repo, cfg)
            splits = {k: v.num_examples for k, v in builder.info.splits.items()} if builder.info.splits else {}
            entry.setdefault("splits", {})[cfg] = splits
            feats = builder.info.features
            if feats is not None:
                entry.setdefault("features", {})[cfg] = str(feats)[:600]
    except Exception as e:  # noqa: BLE001
        entry["builder_error"] = str(e)[:300]
    results[repo] = entry
    print("=" * 80)
    print(json.dumps(entry, indent=2)[:2000])

with open("scripts/dataset_verification.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved scripts/dataset_verification.json")
