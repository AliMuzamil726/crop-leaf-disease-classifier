"""Inspect the chosen data sources without downloading image bytes.

1. ipartzix/Crop_Disease_Image_Dataset — list repo files, count per folder.
2. tirtho149/SAGE-sample — stream rows, count cotton/rice/wheat/maize classes.
3. DigiGreen/Crop_Disease_Images — download annotations.parquet only,
   count cotton rows (images stay on the Hub until needed).
"""
import collections
import json

from huggingface_hub import HfApi

api = HfApi()

print("=" * 70)
print("1) ipartzix/Crop_Disease_Image_Dataset — file listing")
files = api.list_repo_files("ipartzix/Crop_Disease_Image_Dataset", repo_type="dataset")
print(f"total files: {len(files)}")
by_folder = collections.Counter()
for f in files:
    parts = f.split("/")
    if f.lower().endswith((".jpg", ".jpeg", ".png")):
        by_folder["/".join(parts[:-1])] += 1
for folder, n in sorted(by_folder.items()):
    print(f"  {n:6d}  {folder}")
print("sample files:", [f for f in files[:5]])

print("=" * 70)
print("2) tirtho149/SAGE-sample — stream rows, count per (crop, disease)")
from datasets import load_dataset

ds = load_dataset("tirtho149/SAGE-sample", split="train", streaming=True)
counts = collections.Counter()
crop_counts = collections.Counter()
for row in ds:
    counts[(row["crop"], row["disease"])] += 1
    crop_counts[row["crop"]] += 1
print("per crop:", dict(crop_counts))
for (crop, disease), n in sorted(counts.items()):
    if crop in ("Cotton", "Rice", "Wheat", "Corn", "Maize"):
        print(f"  {n:4d}  {crop} / {disease}")

print("=" * 70)
print("3) DigiGreen/Crop_Disease_Images — annotations.parquet, cotton rows")
from huggingface_hub import hf_hub_download

import pandas as pd

parquet = hf_hub_download("DigiGreen/Crop_Disease_Images", "annotations.parquet", repo_type="dataset")
df = pd.read_parquet(parquet)
print(f"rows: {len(df)}  columns: {list(df.columns)}")
cotton = df[df["crop"].str.lower() == "cotton"]
print(f"cotton rows: {len(cotton)}")
print(cotton["diagnosis"].value_counts().to_string())
print("crops present:", sorted(df["crop"].dropna().unique().tolist()))
