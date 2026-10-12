"""
Inspects dataset_v9_spatial_bins dataset schema, control points, scale bins, and splits.
"""

import os
import json
from collections import Counter

root_dir = r"C:\Sources\SIH 2026 Software\audit\dataset_v9_spatial_bins"
spots = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])

total_gt = 0
total_pts = 0
splits = Counter()
sensors = Counter()
scales_found = Counter()
sensor_pair_counts = Counter()

sample_gt_details = []

for s in spots:
    s_path = os.path.join(root_dir, s)
    meta_path = os.path.join(s_path, "metadata.json")
    split = "unknown"
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
            split = meta.get("dataset_split", "unknown")
            splits[split] += 1
            for prod, pinfo in meta.get("products", {}).items():
                sensors[pinfo.get("sensor")] += 1

    gt_jsons = [f for f in os.listdir(s_path) if f.startswith("control_points_gt_") and f.endswith(".json")]
    total_gt += len(gt_jsons)
    for gtf in gt_jsons:
        gt_path = os.path.join(s_path, gtf)
        with open(gt_path) as f:
            gt = json.load(f)
            annot = gt.get("annotation", {})
            pts = annot.get("control_points", [])
            total_pts += len(pts)
            src_s = gt.get("source_sensor", "SRC")
            ref_s = gt.get("reference_sensor", "REF")
            spair = f"{src_s} -> {ref_s}"
            sensor_pair_counts[spair] += 1
            if len(sample_gt_details) < 5:
                sample_gt_details.append({
                    "spot": s,
                    "gt_file": gtf,
                    "src_sensor": src_s,
                    "ref_sensor": ref_s,
                    "src_prod": gt.get("source_product_id"),
                    "ref_prod": gt.get("reference_product_id"),
                    "num_pts": len(pts),
                    "affine_rmse": gt.get("diagnostics", {}).get("affine_model_fit_residual_rmse_px")
                })

    s_scales = [d for d in os.listdir(s_path) if os.path.isdir(os.path.join(s_path, d))]
    for sc in s_scales:
        scales_found[sc] += 1

print("=" * 80)
print("DATASET V9 SPATIAL BINS SCHEMA AUDIT SUMMARY")
print("=" * 80)
print(f"Total Spatial Spots:                {len(spots)}")
print(f"Splits Distribution:               {dict(splits)}")
print(f"Total Ground Truth Control JSONs:   {total_gt}")
print(f"Total Annotated GT Tie-Points:      {total_pts}")
print(f"Sensor Pair Distribution (GT):     {dict(sensor_pair_counts)}")
print(f"Scale Bins across Spots:           {dict(scales_found)}")
print("\nSample Ground Truth JSON Summaries:")
for sg in sample_gt_details:
    print(json.dumps(sg, indent=2))
print("=" * 80)
