"""
Evaluation Engine for Hierarchical Spatial Bins Dataset (schema v9).
Runs SelenLoFTR-X on native multi-resolution multi-sensor scale bins,
validating predicted alignments against manually annotated ground-truth control points.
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

_moonx_dir = Path(__file__).resolve().parent.parent
_repo_root = _moonx_dir.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from MoonX.data.spatial_bins_dataset import SpatialBinsDataset
from MoonX.models.selen_loftr_xfactor import SelenLoFTR_X
from MoonX.tools.evaluate_xfactor_benchmark import evaluate_single_pair


def evaluate_spatial_bins(
    dataset_dir: str = r"C:\Sources\SIH 2026 Software\audit\dataset_v9_spatial_bins",
    output_dir: str = r"C:\Sources\MoonX\results\spatial_bins_evaluation",
    split: str = "all",
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("=" * 80, flush=True)
    print("MOONX SPATIAL BINS MULTI-RESOLUTION & GROUND-TRUTH EVALUATION", flush=True)
    print(f"Dataset Path: {dataset_dir}", flush=True)
    print(f"Split: {split}", flush=True)
    print(f"Device: {device}", flush=True)
    print("=" * 80, flush=True)

    # Initialize Dataset
    dataset = SpatialBinsDataset(
        base_dir=dataset_dir,
        split=split,
        target_size=None,        # NATIVE variable resolution (scale invariant)
        pad_to_multiple=8,       # Pad to grid multiple of 8
    )

    print(f"[Spatial Bins Engine] Loaded {len(dataset)} scale-bin image pair instances.\n", flush=True)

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
            print(f"[Spatial Bins Engine] Loaded checkpoint from {ckpt_path.name}", flush=True)
        except Exception as e:
            print(f"[Spatial Bins Engine WARNING] Could not load checkpoint ({e}), using default weights.", flush=True)
    else:
        print("[Spatial Bins Engine] Using initialized model weights.", flush=True)

    model.eval()

    results = []
    t_start = time.time()

    for idx in range(len(dataset)):
        sample = dataset[idx]
        res = evaluate_single_pair(model, sample, device)

        # Include spot, scale, and GT residual comparison if available
        res["spot_id"] = sample["spot_id"]
        res["scale"] = sample["scale"]
        res["src_shape"] = f"{sample['orig_src_shape'][0]}x{sample['orig_src_shape'][1]}"
        res["ref_shape"] = f"{sample['orig_ref_shape'][0]}x{sample['orig_ref_shape'][1]}"
        res["shape_pair"] = f"SRC ({res['src_shape']}) vs REF ({res['ref_shape']})"
        res["scale_ratio"] = float(sample["scale_ratio"])

        # Compare predicted affine with ground-truth control points if annotated
        res["gt_control_point_rmse_px"] = None
        if sample.get("has_gt") and res["status"] == "SUCCESS" and res.get("M_matrix") is not None:
            gt_pts_src = sample["gt_pts_src"].numpy() # [N, 2]
            gt_pts_ref = sample["gt_pts_ref"].numpy() # [N, 2]
            M_pred = res["M_matrix"] # [2, 3]

            if len(gt_pts_src) > 0:
                pts_src_homo = np.hstack([gt_pts_src, np.ones((len(gt_pts_src), 1))])
                pts_pred_ref = (pts_src_homo @ M_pred.T)[:, :2]
                res_gt = np.linalg.norm(pts_pred_ref - gt_pts_ref, axis=1)
                gt_rmse = float(np.sqrt(np.mean(res_gt**2)))
                res["gt_control_point_rmse_px"] = gt_rmse
                print(f"--> [GT VERIFIED ON SPOT {sample['spot_id']}] Predicted vs GT Control Points RMSE: {gt_rmse:.3f} px", flush=True)

        results.append({k: v for k, v in res.items() if k not in ["pts_s_in", "pts_r_in", "M_matrix", "warped_s"]})

        # Save sample visualization registered output
        if res["status"] == "SUCCESS" and idx % 10 == 0:
            pair_out = os.path.join(output_dir, sample["pair_dir"])
            os.makedirs(pair_out, exist_ok=True)
            cv2.imwrite(os.path.join(pair_out, "registered_source.png"), res["warped_s"])

        if (idx + 1) % 10 == 0 or (idx + 1) == len(dataset):
            print(f"Evaluated [{idx+1:>3}/{len(dataset)}] scale-bin pairs...", flush=True)

    elapsed = time.time() - t_start
    df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "spatial_bins_eval_results.csv")
    df.to_csv(csv_path, index=False)

    success_df = df[df["status"] == "SUCCESS"]

    print("\n" + "=" * 80)
    print("SPATIAL BINS DATASET EVALUATION SUMMARY")
    print("=" * 80)
    print(f"Total Scale-Bin Pairs Evaluated:  {len(df):>8}")
    print(f"Successfully Registered:         {len(success_df):>8} ({len(success_df)/len(df)*100:.1f}%)")
    if len(success_df) > 0:
        print(f"Average Putative Matches:        {success_df['n_putative'].mean():>8.1f}")
        print(f"Average Inliers:                 {success_df['n_inliers'].mean():>8.1f}")
        print(f"Average Inlier Ratio:            {success_df['inlier_ratio'].mean():>8.1f}%")
        print(f"Held-Out RMSE (Mean px):         {success_df['rmse_heldout_px'].mean():>8.3f} pixels")
        print(f"Held-Out Physical RMSE (Median): {success_df['rmse_heldout_m'].median():>8.3f} meters")
        print(f"Sub-Pixel Attainment (<=0.5px):  {success_df['subpixel_pct_0_5px'].mean():>8.1f}%")
        print(f"Spatial Grid Coverage (8x8):     {success_df['grid_coverage'].mean():>8.1f}%")

    print("\nSCORE BREAKDOWN BY SCALE BIN:")
    print("-" * 80)
    if len(success_df) > 0:
        scale_summary = success_df.groupby("scale").agg({
            "pair_dir": "count",
            "n_inliers": "mean",
            "inlier_ratio": "mean",
            "rmse_heldout_px": "mean",
            "rmse_heldout_m": "median",
        }).rename(columns={"pair_dir": "pair_count"})
        print(scale_summary.to_string())
    print("-" * 80)

    print("\nSCORE BREAKDOWN BY SENSOR PAIR:")
    print("-" * 80)
    if len(success_df) > 0:
        sensor_summary = success_df.groupby("sensor_pair").agg({
            "pair_dir": "count",
            "n_inliers": "mean",
            "inlier_ratio": "mean",
            "rmse_heldout_px": "mean",
            "rmse_heldout_m": "median",
        }).rename(columns={"pair_dir": "pair_count"})
        print(sensor_summary.to_string())
    print("-" * 80 + "\n")

    return csv_path


if __name__ == "__main__":
    evaluate_spatial_bins()
