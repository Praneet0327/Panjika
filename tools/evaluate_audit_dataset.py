"""
Multi-Resolution Scale-Invariant Evaluation Engine for Audit Sample Dataset.
Evaluates SelenLoFTR-X on native variable-resolution lunar pairs in:
'C:\\Sources\\SIH 2026 Software\\audit\\t1_regenerated_v9_sample_100'
"""

import os
import sys
import time
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import cv2

# Ensure repository paths are set
_moonx_dir = Path(__file__).resolve().parent.parent
if str(_moonx_dir) not in sys.path:
    sys.path.insert(0, str(_moonx_dir))

from data.xfactor_dataset import XFactorDataset
from models.selen_loftr_xfactor import SelenLoFTR_X
from tools.evaluate_xfactor_benchmark import evaluate_single_pair


def evaluate_audit_dataset(
    dataset_dir: str = r"C:\Sources\SIH 2026 Software\audit\t1_regenerated_v9_sample_100",
    output_dir: str = r"C:\Sources\MoonX\results\audit_v9_evaluation",
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print("MOONX MULTI-RESOLUTION SCALE-INVARIANT EVALUATION")
    print(f"Dataset Path: {dataset_dir}")
    print(f"Device: {device}")
    print("=" * 80)

    # Initialize Dataset with NATIVE variable resolutions
    dataset = XFactorDataset(
        base_dir=dataset_dir,
        target_size=None,        # NATIVE variable resolution (no forced 512x512 distortion)
        pad_to_multiple=8,       # Pad to grid multiple of 8
    )

    print(f"[Audit Engine] Loaded {len(dataset)} multi-resolution lunar image pairs.\n")

    # Load Model
    model = SelenLoFTR_X(d_model=128, n_heads=4, num_layers=2).to(device)
    ckpt_candidates = [
        _moonx_dir / "weights" / "selen_loftr_xfactor_best.pt",
        _moonx_dir / "weights" / "selen_loftr_best.pt",
    ]
    ckpt_path = next((c for c in ckpt_candidates if c.exists()), None)
    if ckpt_path:
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            state_dict = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state_dict, strict=False)
            print(f"[Audit Engine] Loaded checkpoint from {ckpt_path.name}")
        except Exception as e:
            print(f"[Audit Engine WARNING] Could not load checkpoint ({e}), using default weights.")
    else:
        print("[Audit Engine] Using initialized model weights.")

    model.eval()

    results = []
    t_start = time.time()

    for idx in range(len(dataset)):
        sample = dataset[idx]
        res = evaluate_single_pair(model, sample, device)

        # Include native shape info in recorded results
        res["src_shape"] = f"{sample['orig_src_shape'][0]}x{sample['orig_src_shape'][1]}"
        res["ref_shape"] = f"{sample['orig_ref_shape'][0]}x{sample['orig_ref_shape'][1]}"
        res["shape_pair"] = f"SRC ({res['src_shape']}) vs REF ({res['ref_shape']})"
        res["scale_ratio"] = float(sample["scale_ratio"])

        results.append({k: v for k, v in res.items() if k not in ["pts_s_in", "pts_r_in", "M_matrix", "warped_s"]})

        # Save registered sample output
        if res["status"] == "SUCCESS":
            pair_out = os.path.join(output_dir, sample["pair_dir"])
            os.makedirs(pair_out, exist_ok=True)
            cv2.imwrite(os.path.join(pair_out, "registered_source.png"), res["warped_s"])

        if (idx + 1) % 10 == 0 or (idx + 1) == len(dataset):
            print(f"Evaluated [{idx+1:>2}/{len(dataset)}] pairs...", flush=True)

    elapsed = time.time() - t_start
    df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "audit_eval_results.csv")
    df.to_csv(csv_path, index=False)

    success_df = df[df["status"] == "SUCCESS"]

    print("\n" + "=" * 80)
    print("AUDIT DATASET EVALUATION SUMMARY (NATIVE MULTI-RESOLUTION PAIRS)")
    print("=" * 80)
    print(f"Total Pairs Evaluated:            {len(df):>8}")
    print(f"Successfully Registered:         {len(success_df):>8} ({len(success_df)/len(df)*100:.1f}%)")
    if len(success_df) > 0:
        print(f"Average Putative Matches:        {success_df['n_putative'].mean():>8.1f}")
        print(f"Average Inliers:                 {success_df['n_inliers'].mean():>8.1f}")
        print(f"Average Inlier Ratio:            {success_df['inlier_ratio'].mean():>8.1f}%")
        print(f"Held-Out RMSE (Mean px):         {success_df['rmse_heldout_px'].mean():>8.3f} pixels")
        print(f"Held-Out Physical RMSE (Median): {success_df['rmse_heldout_m'].median():>8.3f} meters")
        print(f"Sub-Pixel Attainment (<=0.5px):  {success_df['subpixel_pct_0_5px'].mean():>8.1f}%")
        print(f"Spatial Grid Coverage (8x8):     {success_df['grid_coverage'].mean():>8.1f}%")
        print(f"Spatial Shannon Entropy:         {success_df['spatial_entropy'].mean():>8.1f}%")
        print(f"SSIM Improvement:                {success_df['ssim_before'].mean():.3f} -> {success_df['ssim_after'].mean():.3f}")

    print("\nSCORE BREAKDOWN BY RESOLUTION SHAPE PAIR:")
    print("-" * 80)
    if len(success_df) > 0:
        shape_summary = success_df.groupby("shape_pair").agg({
            "pair_dir": "count",
            "n_inliers": "mean",
            "inlier_ratio": "mean",
            "rmse_heldout_px": "mean",
            "rmse_heldout_m": "median",
        }).rename(columns={"pair_dir": "pair_count"})
        print(shape_summary.to_string())
    print("-" * 80 + "\n")

    return csv_path


if __name__ == "__main__":
    evaluate_audit_dataset()
