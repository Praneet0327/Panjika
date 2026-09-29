"""
Comprehensive Benchmark & Evaluation Engine for X-Factor Lunar Pairs.
Strictly executed on NVIDIA CUDA GPU.
Computes all scores required by ISRO Problem Statement 26166 & Planetary Photogrammetry:
  - Inlier Match Count & Inlier Ratio (%)
  - Held-out Geometric RMSE (pixels and meters) on 20% validation split per image
  - 50th (Median) and 90th percentile sub-pixel residuals
  - Spatial Uniformity Coverage Score (8x8 grid cell coverage across 512x512 frame)
  - Normalized Spatial Shannon Entropy
  - Pre- vs Post-Registration Mutual Information (MI) and SSIM
  - Generates Registered Product and Correspondence Plots
"""

import os
import sys
import time
import math
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import cv2
from skimage.metrics import structural_similarity as ssim_fn
from torch.utils.data import DataLoader

_moonx_dir = Path(__file__).resolve().parent.parent
_repo_root = _moonx_dir.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from MoonX.data.xfactor_dataset import XFactorDataset
from MoonX.models.selen_loftr_xfactor import SelenLoFTR_X
from MoonX.core.anms import adaptive_non_maximal_suppression


def compute_mutual_information(img1: np.ndarray, img2: np.ndarray, bins: int = 64) -> float:
    """
    Computes Mutual Information between two grayscale images [0, 255].
    """
    hgram, _, _ = np.histogram2d(img1.ravel(), img2.ravel(), bins=bins)
    pxy = hgram / float(np.sum(hgram))
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)
    px_py = px[:, None] * py[None, :]
    nzs = pxy > 0
    return float(np.sum(pxy[nzs] * np.log2(pxy[nzs] / px_py[nzs])))


def compute_spatial_uniformity(pts: np.ndarray, img_shape: Tuple[int, int] = (512, 512), grid_dim: int = 8) -> Tuple[float, float]:
    """
    Computes spatial distribution uniformity of match points across an 8x8 grid (64 cells).
    Returns:
      coverage: Fraction of 64 grid cells containing at least 1 inlier (0.0 to 1.0).
      norm_entropy: Normalized Shannon spatial entropy (0.0 to 1.0, where 1.0 = perfectly uniform).
    """
    if len(pts) == 0:
        return 0.0, 0.0

    h, w = img_shape[:2]
    cell_w = max(1e-6, w / float(grid_dim))
    cell_h = max(1e-6, h / float(grid_dim))
    grid_counts = np.zeros((grid_dim, grid_dim), dtype=int)

    for pt in pts:
        x, y = pt[0], pt[1]
        gx = min(max(int(x // cell_w), 0), grid_dim - 1)
        gy = min(max(int(y // cell_h), 0), grid_dim - 1)
        grid_counts[gy, gx] += 1

    total_cells = grid_dim * grid_dim
    occupied_cells = int(np.sum(grid_counts > 0))
    coverage = occupied_cells / float(total_cells)

    # Normalized Shannon Entropy
    probs = grid_counts.flatten() / float(len(pts))
    nz_probs = probs[probs > 0]
    entropy = -np.sum(nz_probs * np.log2(nz_probs))
    max_entropy = math.log2(total_cells)
    norm_entropy = float(entropy / max_entropy) if max_entropy > 0 else 0.0

    return float(coverage), float(norm_entropy)


def evaluate_single_pair(
    model: nn.Module,
    sample: Dict[str, Any],
    device: torch.device,
    ransac_thresh: float = 3.0,
    anms_points: int = 500,
) -> Dict[str, Any]:
    """
    Runs GPU inference and photogrammetric evaluation on a single lunar pair supporting native variable resolutions.
    """
    source_t = sample["source"]
    ref_t = sample["reference"]
    ephem_t = sample["ephemeris"]

    if source_t.dim() == 3:
        source_t = source_t.unsqueeze(0)
    if ref_t.dim() == 3:
        ref_t = ref_t.unsqueeze(0)
    if ephem_t.dim() == 1:
        ephem_t = ephem_t.unsqueeze(0)

    source_t = source_t.to(device)
    ref_t = ref_t.to(device)
    ephem_t = ephem_t.to(device)

    with torch.no_grad():
        out = model(source_t, ref_t, ephem_t)

    pts_s = out["pts_A"].cpu().numpy()
    pts_r = out["pts_B"].cpu().numpy()
    conf = out["confidence"].cpu().numpy()

    # Map back from padding if pad_src/pad_ref were applied
    pad_s = sample.get("pad_src", (0, 0, 0, 0))
    pad_r = sample.get("pad_ref", (0, 0, 0, 0))

    if isinstance(pad_s, torch.Tensor):
        pad_s = pad_s.numpy()
    if isinstance(pad_r, torch.Tensor):
        pad_r = pad_r.numpy()

    if len(pts_s) > 0:
        pts_s[:, 0] -= pad_s[1] # left
        pts_s[:, 1] -= pad_s[0] # top
        pts_r[:, 0] -= pad_r[1] # left
        pts_r[:, 1] -= pad_r[0] # top

    n_putative = len(pts_s)
    pair_dir = sample["pair_dir"]
    sensor_pair = sample["sensor_pair"]
    scale = sample["scale"]
    res_s = sample["source_res_m"]
    res_r = sample["ref_res_m"]

    raw_s = sample["source_raw"]
    raw_r = sample["ref_raw"]
    if isinstance(raw_s, torch.Tensor):
        raw_s = raw_s.cpu().numpy()
    if isinstance(raw_r, torch.Tensor):
        raw_r = raw_r.cpu().numpy()

    raw_s = raw_s.astype(np.float32)
    raw_r = raw_r.astype(np.float32)

    h_s, w_s = raw_s.shape[:2]
    h_r, w_r = raw_r.shape[:2]

    # Normalize raw images for visual metrics
    raw_s_u8 = cv2.normalize(raw_s, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    raw_r_u8 = cv2.normalize(raw_r, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Pre-registration alignment for SSIM/MI baseline comparison
    raw_s_res_for_baseline = cv2.resize(raw_s_u8, (w_r, h_r), interpolation=cv2.INTER_LINEAR)
    mi_before = compute_mutual_information(raw_s_res_for_baseline, raw_r_u8)
    ssim_before = float(ssim_fn(raw_s_res_for_baseline, raw_r_u8, data_range=255))

    if n_putative < 4:
        return {
            "pair_dir": pair_dir,
            "sensor_pair": sensor_pair,
            "scale": scale,
            "n_putative": n_putative,
            "n_inliers": 0,
            "inlier_ratio": 0.0,
            "rmse_fit_px": None,
            "rmse_heldout_px": None,
            "rmse_heldout_m": None,
            "residual_p50_px": None,
            "residual_p90_px": None,
            "subpixel_pct_0_5px": 0.0,
            "grid_coverage": 0.0,
            "spatial_entropy": 0.0,
            "mi_before": mi_before,
            "mi_after": mi_before,
            "ssim_before": ssim_before,
            "ssim_after": ssim_before,
            "status": "INSUFFICIENT_POINTS"
        }

    # Optional ANMS for uniform spatial distribution
    if n_putative > anms_points:
        anms_idx = adaptive_non_maximal_suppression(pts_s, conf, num_points=anms_points)
        pts_s = pts_s[anms_idx]
        pts_r = pts_r[anms_idx]
        conf = conf[anms_idx]
        n_putative = len(pts_s)

    # Estimate affine transform with RANSAC
    M_affine, inlier_mask = cv2.estimateAffine2D(
        pts_s, pts_r, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh, maxIters=5000
    )

    if M_affine is None or inlier_mask is None:
        inliers_count = 0
    else:
        inliers_count = int(np.sum(inlier_mask))

    if inliers_count < 4 or M_affine is None:
        return {
            "pair_dir": pair_dir,
            "sensor_pair": sensor_pair,
            "scale": scale,
            "n_putative": n_putative,
            "n_inliers": inliers_count,
            "inlier_ratio": float(inliers_count / n_putative) if n_putative else 0.0,
            "rmse_fit_px": None,
            "rmse_heldout_px": None,
            "rmse_heldout_m": None,
            "residual_p50_px": None,
            "residual_p90_px": None,
            "subpixel_pct_0_5px": 0.0,
            "grid_coverage": 0.0,
            "spatial_entropy": 0.0,
            "mi_before": mi_before,
            "mi_after": mi_before,
            "ssim_before": ssim_before,
            "ssim_after": ssim_before,
            "status": "RANSAC_FAILED"
        }

    inlier_idx = np.where(inlier_mask.ravel() == 1)[0]
    pts_s_in = pts_s[inlier_idx]
    pts_r_in = pts_r[inlier_idx]

    # Held-out split (80% fit, 20% held-out test)
    n_in = len(pts_s_in)
    np.random.seed(42)
    perm = np.random.permutation(n_in)
    n_heldout = max(1, int(0.20 * n_in))
    idx_fit = perm[n_heldout:]
    idx_heldout = perm[:n_heldout]

    pts_s_fit = pts_s_in[idx_fit]
    pts_r_fit = pts_r_in[idx_fit]
    pts_s_test = pts_s_in[idx_heldout]
    pts_r_test = pts_r_in[idx_heldout]

    # Fit final affine on 80%
    M_fit, _ = cv2.estimateAffine2D(pts_s_fit, pts_r_fit, method=cv2.LMEDS)
    if M_fit is None:
        M_fit = M_affine

    # Compute errors on fit points
    pts_s_fit_homo = np.hstack([pts_s_fit, np.ones((len(pts_s_fit), 1))])
    pts_pred_fit = (pts_s_fit_homo @ M_fit.T)[:, :2]
    res_fit = np.linalg.norm(pts_pred_fit - pts_r_fit, axis=1)
    rmse_fit_px = float(np.sqrt(np.mean(res_fit**2)))

    # Compute HONEST error on HELD-OUT 20% points
    pts_s_test_homo = np.hstack([pts_s_test, np.ones((len(pts_s_test), 1))])
    pts_pred_test = (pts_s_test_homo @ M_fit.T)[:, :2]
    res_test = np.linalg.norm(pts_pred_test - pts_r_test, axis=1)
    rmse_heldout_px = float(np.sqrt(np.mean(res_test**2)))
    rmse_heldout_m = float(rmse_heldout_px * res_s)

    p50_px = float(np.median(res_test))
    p90_px = float(np.percentile(res_test, 90))
    subpixel_pct = float(np.mean(res_test <= 0.5) * 100.0)

    # Spatial uniformity across native source shape
    grid_cov, spat_entropy = compute_spatial_uniformity(pts_s_in, img_shape=(h_s, w_s), grid_dim=8)

    # Warp registered source image into reference frame
    warped_s = cv2.warpAffine(raw_s_u8, M_fit, (w_r, h_r), borderMode=cv2.BORDER_REFLECT)
    mi_after = compute_mutual_information(warped_s, raw_r_u8)
    ssim_after = float(ssim_fn(warped_s, raw_r_u8, data_range=255))

    return {
        "pair_dir": pair_dir,
        "sensor_pair": sensor_pair,
        "scale": scale,
        "n_putative": n_putative,
        "n_inliers": inliers_count,
        "inlier_ratio": float(inliers_count / n_putative * 100.0),
        "rmse_fit_px": rmse_fit_px,
        "rmse_heldout_px": rmse_heldout_px,
        "rmse_heldout_m": rmse_heldout_m,
        "residual_p50_px": p50_px,
        "residual_p90_px": p90_px,
        "subpixel_pct_0_5px": subpixel_pct,
        "grid_coverage": float(grid_cov * 100.0),
        "spatial_entropy": float(spat_entropy * 100.0),
        "mi_before": mi_before,
        "mi_after": mi_after,
        "ssim_before": ssim_before,
        "ssim_after": ssim_after,
        "status": "SUCCESS",
        "pts_s_in": pts_s_in,
        "pts_r_in": pts_r_in,
        "M_matrix": M_fit,
        "warped_s": warped_s,
    }


def evaluate_test_split(
    checkpoint_path: str = r"C:\Users\prane\Desktop\Selenographia\MoonX\weights\selen_loftr_xfactor_best.pt",
    output_dir: str = r"C:\Users\prane\Desktop\Selenographia\X-Factor\results",
    save_visualizations: int = 10,
):
    os.makedirs(output_dir, exist_ok=True)
    assert torch.cuda.is_available(), "[FATAL] CUDA GPU is required for evaluation!"
    device = torch.device("cuda:0")

    print("\n" + "=" * 80)
    print("X-FACTOR LUNAR BENCHMARK: HELD-OUT TEST EVALUATION ON NVIDIA GPU")
    print(f"Active GPU: {torch.cuda.get_device_name(0)}")
    print(f"Checkpoint: {checkpoint_path}")
    print("=" * 80)

    # Load model
    model = SelenLoFTR_X(d_model=128, n_heads=4, num_layers=2).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    print("[MoonX GPU] Loaded fine-tuned SelenLoFTR-X checkpoint successfully.", flush=True)

    # Load test dataset
    test_dataset = XFactorDataset(split="test")
    print(f"[MoonX GPU] Total Test Pairs to Evaluate: {len(test_dataset)}\n", flush=True)

    results = []
    viz_saved = 0

    t_start = time.time()
    for idx in range(len(test_dataset)):
        sample = test_dataset[idx]
        res = evaluate_single_pair(model, sample, device)
        results.append({k: v for k, v in res.items() if k not in ["pts_s_in", "pts_r_in", "M_matrix", "warped_s"]})

        # Save sample visualization registered products
        if res["status"] == "SUCCESS" and viz_saved < save_visualizations:
            pair_out_dir = os.path.join(output_dir, res["pair_dir"])
            os.makedirs(pair_out_dir, exist_ok=True)

            # Save registered source
            cv2.imwrite(os.path.join(pair_out_dir, "registered_source.png"), res["warped_s"])

            # Checkerboard overlay
            r_u8 = cv2.normalize(sample["ref_raw"].cpu().numpy(), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            chk = res["warped_s"].copy()
            step_size = 64
            for y in range(0, 512, step_size):
                for x in range(0, 512, step_size):
                    if ((y // step_size) + (x // step_size)) % 2 == 1:
                        chk[y:y+step_size, x:x+step_size] = r_u8[y:y+step_size, x:x+step_size]
            cv2.imwrite(os.path.join(pair_out_dir, "checkerboard_alignment.png"), chk)
            viz_saved += 1

        if (idx + 1) % 25 == 0 or (idx + 1) == len(test_dataset):
            print(f"Evaluated [{idx+1:>3}/{len(test_dataset)}] pairs...", flush=True)

    total_time = time.time() - t_start
    df_res = pd.DataFrame(results)

    # Save CSV
    csv_out = os.path.join(output_dir, "test_evaluation_scores.csv")
    df_res.to_csv(csv_out, index=False)
    print(f"\n[MoonX GPU] Evaluation scores saved to: {csv_out}")

    # Summary table
    success_df = df_res[df_res["status"] == "SUCCESS"]

    print("\n" + "=" * 80)
    print("X-FACTOR LUNAR BENCHMARK: FINAL EVALUATION SCORES (HELD-OUT TEST SET)")
    print("=" * 80)
    print(f"Total Test Pairs:               {len(df_res):>8}")
    print(f"Successfully Registered:        {len(success_df):>8} ({len(success_df)/len(df_res)*100:.1f}%)")
    print(f"Average Putative Matches:       {success_df['n_putative'].mean():>8.1f}")
    print(f"Average Inlier Count:           {success_df['n_inliers'].mean():>8.1f}")
    print(f"Average Inlier Ratio:           {success_df['inlier_ratio'].mean():>8.1f}%")
    print(f"Held-Out RMSE (Mean):           {success_df['rmse_heldout_px'].mean():>8.3f} pixels")
    print(f"Held-Out RMSE (Median P50):     {success_df['residual_p50_px'].median():>8.3f} pixels")
    print(f"Held-Out Physical RMSE:         {success_df['rmse_heldout_m'].median():>8.3f} meters")
    print(f"Sub-Pixel Attainment (<=0.5px): {success_df['subpixel_pct_0_5px'].mean():>8.1f}%")
    print(f"Spatial Grid Coverage (8x8):    {success_df['grid_coverage'].mean():>8.1f}%")
    print(f"Spatial Shannon Entropy:        {success_df['spatial_entropy'].mean():>8.1f}%")
    print(f"Mutual Information Improvement: {success_df['mi_before'].mean():.3f} -> {success_df['mi_after'].mean():.3f}")
    print(f"SSIM Improvement:               {success_df['ssim_before'].mean():.3f} -> {success_df['ssim_after'].mean():.3f}")
    print(f"Total GPU Evaluation Time:      {total_time:.2f} seconds ({total_time/len(df_res):.3f}s/pair)")
    print("=" * 80)

    # Per-Sensor breakdown table
    print("\nSCORES BREAKDOWN BY SENSOR COMBINATION:")
    print("-" * 80)
    summary_by_sensor = success_df.groupby("sensor_pair").agg({
        "pair_dir": "count",
        "n_inliers": "mean",
        "inlier_ratio": "mean",
        "rmse_heldout_px": "mean",
        "rmse_heldout_m": "median",
        "grid_coverage": "mean",
    }).rename(columns={"pair_dir": "pairs_count"})
    print(summary_by_sensor.to_string())
    print("-" * 80 + "\n")

    return csv_out


if __name__ == "__main__":
    evaluate_test_split()
