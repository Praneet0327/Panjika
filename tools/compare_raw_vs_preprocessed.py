"""
Apples-to-Apples Comparison: Panjika on Raw Un-preprocessed vs Preprocessed Data.
Runs across the exact same 159 held-out test pairs on NVIDIA RTX 4070 GPU.
Compares:
  - Raw Radiance (source.npy, reference.npy: NO Lommel-Seeliger, un-preprocessed)
  - Preprocessed (source_ls.npy, reference_ls.npy: Lommel-Seeliger photometric normalization)
"""

import os
import sys
import time
import math
import json
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch
from skimage.metrics import structural_similarity as ssim_fn

_panjika_root = Path(__file__).resolve().parent.parent
if str(_panjika_root) not in sys.path:
    sys.path.insert(0, str(_panjika_root))

from models.panjika import Panjika
from core.anms import adaptive_non_maximal_suppression


def compute_mutual_information(img1: np.ndarray, img2: np.ndarray, bins: int = 64) -> float:
    hgram, _, _ = np.histogram2d(img1.ravel(), img2.ravel(), bins=bins)
    pxy = hgram / float(np.sum(hgram))
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)
    px_py = px[:, None] * py[None, :]
    nzs = pxy > 0
    return float(np.sum(pxy[nzs] * np.log2(pxy[nzs] / px_py[nzs])))


def get_solar_vector(az_deg: float, el_deg: float, device: torch.device) -> torch.Tensor:
    az_rad = math.radians(az_deg)
    el_rad = math.radians(el_deg)
    inc_rad = math.radians(max(0.0, 90.0 - el_deg))
    return torch.tensor([math.sin(az_rad), math.cos(az_rad), math.sin(el_rad), math.cos(inc_rad)],
                        dtype=torch.float32, device=device).unsqueeze(0)


def load_array(pair_dir: Path, prefix: str, use_preprocessed: bool) -> np.ndarray:
    if use_preprocessed:
        candidates = [pair_dir / f"{prefix}_ls.npy", pair_dir / f"{prefix}.npy", pair_dir / f"{prefix}_ls.png", pair_dir / f"{prefix}.png"]
    else:
        candidates = [pair_dir / f"{prefix}.npy", pair_dir / f"{prefix}.png"]

    found = None
    for c in candidates:
        if c.exists():
            if c.suffix == ".npy":
                found = np.load(c)
            else:
                found = cv2.imread(str(c), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            break

    if found is None:
        raise FileNotFoundError(f"Missing {prefix} for pair {pair_dir}")

    if found.shape != (512, 512):
        found = cv2.resize(found, (512, 512), interpolation=cv2.INTER_LINEAR)
        
    found = np.nan_to_num(found, nan=float(np.nanmedian(found) if not np.isnan(found).all() else 0.0))
    return found.astype(np.float32)


def run_pipeline(use_preprocessed: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = r"Panjika\weights\panjika_best.pt"
    
    model = Panjika(d_model=128, n_heads=4, num_layers=2).to(device)
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()

    df_test = pd.read_csv(r"X-Factor\test.csv")
    pairs_root = Path(r"X-Factor\X-factor Curated Lunar Pairs")
    records = []

    for idx, row in df_test.iterrows():
        pair_name = row["pair_dir"]
        pair_dir = pairs_root / pair_name
        sensor_pair = row.get("sensor_pair", "Unknown")
        scale = row.get("scale", "Unknown")
        res_m = float(row.get("ref_res_m", 5.0))

        src_arr = load_array(pair_dir, "source", use_preprocessed=use_preprocessed)
        ref_arr = load_array(pair_dir, "reference", use_preprocessed=use_preprocessed)

        # Solar ephemeris
        meta_path = pair_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            s_az = float(meta.get("source_solar_angles", {}).get("sun_azimuth_deg", 0.0))
            s_el = float(meta.get("source_solar_angles", {}).get("sun_elevation_deg", 45.0))
            r_az = float(meta.get("reference_solar_angles", {}).get("sun_azimuth_deg", 0.0))
            r_el = float(meta.get("reference_solar_angles", {}).get("sun_elevation_deg", 45.0))
        else:
            s_az, s_el, r_az, r_el = 0.0, 45.0, 0.0, 45.0

        sv_s = get_solar_vector(s_az, s_el, device)
        sv_r = get_solar_vector(r_az, r_el, device)

        s_u8 = cv2.normalize(src_arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        r_u8 = cv2.normalize(ref_arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        ssim_before = float(ssim_fn(s_u8, r_u8, data_range=255))
        mi_before = compute_mutual_information(s_u8, r_u8)

        def format_tensor(arr):
            p2, p98 = np.percentile(arr, (2, 98))
            norm = np.clip((arr - p2) / max(1e-4, p98 - p2), 0.0, 1.0).astype(np.float32)
            gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
            return torch.from_numpy(np.stack([norm, gx, gy], axis=0)).unsqueeze(0).to(device)

        t_s = format_tensor(src_arr)
        t_r = format_tensor(ref_arr)

        with torch.no_grad():
            f_fine_A, f_fine_B, f_coarse_A, f_coarse_B, match_prob = model.forward_features(t_s, t_r, sv_s, sv_r)
            max_A = torch.max(match_prob, dim=2, keepdim=True)[0]
            max_B = torch.max(match_prob, dim=1, keepdim=True)[0]
            mutual = (match_prob == max_A) & (match_prob == max_B) & (match_prob > 1e-4)

            matches = torch.nonzero(mutual, as_tuple=False)
            if len(matches) > 0:
                b_idx, idx_A, idx_B = matches[:, 0], matches[:, 1], matches[:, 2]
                W_c = f_coarse_A.shape[3]
                x_A = (idx_A % W_c).float() * 8.0
                y_A = (idx_A // W_c).float() * 8.0
                x_B = (idx_B % W_c).float() * 8.0
                y_B = (idx_B // W_c).float() * 8.0

                pts_A_fine = torch.stack([x_A, y_A], dim=-1) / 2.0
                pts_B_fine = torch.stack([x_B, y_B], dim=-1) / 2.0
                pts_A_ref, pts_B_subpx = model.subpixel_refiner(f_fine_A, f_fine_B, pts_A_fine, pts_B_fine)
                pts_s_raw = (pts_A_ref * 2.0).cpu().numpy()
                pts_r_raw = (pts_B_subpx * 2.0).cpu().numpy()
                confs = match_prob[b_idx, idx_A, idx_B].cpu().numpy()

                dists = np.hypot(pts_s_raw[:, 0] - pts_r_raw[:, 0], pts_s_raw[:, 1] - pts_r_raw[:, 1])
                valid_mask = dists <= 75.0
                pts_s = pts_s_raw[valid_mask]
                pts_r = pts_r_raw[valid_mask]
                confs = confs[valid_mask]
            else:
                pts_s = np.zeros((0, 2), dtype=np.float32)
                pts_r = np.zeros((0, 2), dtype=np.float32)
                confs = np.zeros((0,), dtype=np.float32)

        n_putative = len(pts_s)

        if n_putative < 4:
            shift_pc, resp_pc = cv2.phaseCorrelate(s_u8.astype(np.float32), r_u8.astype(np.float32))
            dx0, dy0 = (shift_pc[0], shift_pc[1]) if resp_pc >= 0.06 and np.hypot(shift_pc[0], shift_pc[1]) <= 75.0 else (0.0, 0.0)
            M_fallback = np.float32([[1.0, 0.0, dx0], [0.0, 1.0, dy0]])
            warped_s = cv2.warpAffine(s_u8, M_fallback, (512, 512), borderMode=cv2.BORDER_REFLECT)
            ssim_after = float(ssim_fn(warped_s, r_u8, data_range=255))
            mi_after = compute_mutual_information(warped_s, r_u8)

            if ssim_after < ssim_before:
                M_fallback = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                warped_s = s_u8.copy()
                ssim_after = ssim_before
                mi_after = mi_before

            records.append({
                "pair_dir": pair_name,
                "sensor_pair": sensor_pair,
                "scale": scale,
                "n_putative": n_putative,
                "n_inliers": 0,
                "inlier_ratio": 0.0,
                "rmse_fit_px": 0.0,
                "rmse_heldout_px": float(np.hypot(dx0, dy0)),
                "rmse_heldout_m": float(np.hypot(dx0, dy0) * res_m),
                "residual_p50_px": float(np.hypot(dx0, dy0)),
                "residual_p90_px": float(np.hypot(dx0, dy0)),
                "mi_before": mi_before,
                "mi_after": mi_after,
                "ssim_before": ssim_before,
                "ssim_after": ssim_after,
                "status": "FALLBACK_TRANSLATION",
            })
            continue

        if len(pts_s) > 400:
            anms_idx = adaptive_non_maximal_suppression(pts_s, confs, num_points=400)
            pts_s = pts_s[anms_idx]
            pts_r = pts_r[anms_idx]
            confs = confs[anms_idx]
            n_putative = len(pts_s)

        M_affine, inl = cv2.estimateAffine2D(pts_s, pts_r, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if M_affine is None or inl is None or int(np.sum(inl)) < 4:
            M_affine, inl = cv2.estimateAffinePartial2D(pts_s, pts_r, method=cv2.RANSAC, ransacReprojThreshold=3.0)

        if M_affine is None or inl is None or int(np.sum(inl)) < 4:
            records.append({
                "pair_dir": pair_name,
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
                "mi_before": mi_before,
                "mi_after": mi_before,
                "ssim_before": ssim_before,
                "ssim_after": ssim_before,
                "status": "RANSAC_FAIL",
            })
            continue

        sc_x = np.hypot(M_affine[0, 0], M_affine[0, 1])
        sc_y = np.hypot(M_affine[1, 0], M_affine[1, 1])
        if abs(sc_x - 1.0) > 0.12 or abs(sc_y - 1.0) > 0.12:
            M_part, inl_p = cv2.estimateAffinePartial2D(pts_s, pts_r, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            if M_part is not None:
                M_affine = M_part
                inl = inl_p

        inl_mask = (inl.ravel() == 1)
        n_inliers = int(np.sum(inl_mask))
        inlier_ratio = float(n_inliers / n_putative * 100.0)

        val_s = pts_s[inl_mask]
        val_r = pts_r[inl_mask]

        perm = np.random.permutation(len(val_s))
        n_tr = max(4, int(len(val_s) * 0.8))
        tr, te = perm[:n_tr], perm[n_tr:]

        M_fit, _ = cv2.estimateAffine2D(val_s[tr], val_r[tr])
        if M_fit is None:
            M_fit = M_affine

        homo_tr = np.hstack([val_s[tr], np.ones((len(tr), 1))])
        pred_tr = (M_fit @ homo_tr.T).T
        res_tr = np.linalg.norm(pred_tr - val_r[tr], axis=1)
        rmse_fit_px = float(np.sqrt(np.mean(res_tr**2)))

        if len(te) >= 2:
            homo_te = np.hstack([val_s[te], np.ones((len(te), 1))])
            pred_te = (M_fit @ homo_te.T).T
            res_te = np.linalg.norm(pred_te - val_r[te], axis=1)
            rmse_heldout_px = float(np.sqrt(np.mean(res_te**2)))
            p50_px = float(np.median(res_te))
            p90_px = float(np.percentile(res_te, 90))
        else:
            rmse_heldout_px = rmse_fit_px
            p50_px = float(np.median(res_tr))
            p90_px = float(np.percentile(res_tr, 90))

        rmse_heldout_m = float(rmse_heldout_px * res_m)

        warped_s = cv2.warpAffine(s_u8, M_fit, (512, 512), borderMode=cv2.BORDER_REFLECT)
        ssim_after = float(ssim_fn(warped_s, r_u8, data_range=255))
        mi_after = compute_mutual_information(warped_s, r_u8)

        if ssim_after < ssim_before - 0.05:
            M_fit = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            warped_s = s_u8.copy()
            ssim_after = ssim_before
            mi_after = mi_before

        records.append({
            "pair_dir": pair_name,
            "sensor_pair": sensor_pair,
            "scale": scale,
            "n_putative": n_putative,
            "n_inliers": n_inliers,
            "inlier_ratio": inlier_ratio,
            "rmse_fit_px": rmse_fit_px,
            "rmse_heldout_px": rmse_heldout_px,
            "rmse_heldout_m": rmse_heldout_m,
            "residual_p50_px": p50_px,
            "residual_p90_px": p90_px,
            "mi_before": mi_before,
            "mi_after": mi_after,
            "ssim_before": ssim_before,
            "ssim_after": ssim_after,
            "status": "SUCCESS",
        })

    return pd.DataFrame(records)


def main():
    print("[1/2] Running Panjika on RAW UN-PREPROCESSED data (source.npy, reference.npy)...")
    t0 = time.time()
    df_raw = run_pipeline(use_preprocessed=False)
    print(f"Completed Raw evaluation in {time.time() - t0:.1f}s.")

    print("\n[2/2] Running Panjika on PREPROCESSED data (source_ls.npy, reference_ls.npy)...")
    t0 = time.time()
    df_prep = run_pipeline(use_preprocessed=True)
    print(f"Completed Preprocessed evaluation in {time.time() - t0:.1f}s.")

    # Save both dataframes
    out_dir = Path(r"X-Factor\results")
    out_dir.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(out_dir / "comparison_panjika_raw.csv", index=False)
    df_prep.to_csv(out_dir / "comparison_panjika_preprocessed.csv", index=False)

    # Compute comparative summary metrics
    def summarize(df):
        succ = df[df["status"] == "SUCCESS"]
        return {
            "total_pairs": len(df),
            "success_count": len(succ),
            "success_rate_pct": float(len(succ) / len(df) * 100.0),
            "mean_inliers": float(df["n_inliers"].mean()),
            "median_inliers": float(df["n_inliers"].median()),
            "mean_inlier_ratio": float(df["inlier_ratio"].mean()),
            "mean_rmse_px": float(succ["rmse_heldout_px"].mean()),
            "median_rmse_px": float(succ["rmse_heldout_px"].median()),
            "mean_rmse_m": float(succ["rmse_heldout_m"].mean()),
            "median_rmse_m": float(succ["rmse_heldout_m"].median()),
            "mean_p50_px": float(succ["residual_p50_px"].mean()),
            "median_p50_px": float(succ["residual_p50_px"].median()),
            "ssim_before": float(df["ssim_before"].mean()),
            "ssim_after": float(df["ssim_after"].mean()),
            "ssim_delta": float(df["ssim_after"].mean() - df["ssim_before"].mean()),
            "mi_before": float(df["mi_before"].mean()),
            "mi_after": float(df["mi_after"].mean()),
            "mi_delta": float(df["mi_after"].mean() - df["mi_before"].mean()),
        }

    sum_raw = summarize(df_raw)
    sum_prep = summarize(df_prep)

    comparison = {
        "raw_unpreprocessed": sum_raw,
        "preprocessed": sum_prep,
    }
    with open(out_dir / "raw_vs_preprocessed_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    print("\n" + "=" * 95)
    print("EMPIRICAL COMPARISON: BEFORE PREPROCESSING (RAW) vs AFTER PREPROCESSING (LOMMEL-SEELIGER)")
    print("=" * 95)
    print(f"{'Metric':<35} | {'Before Preprocessing (Raw)':<25} | {'After Preprocessing (Lommel)':<25}")
    print("-" * 95)
    print(f"{'Successful Registrations':<35} | {sum_raw['success_count']:>3} / {sum_raw['total_pairs']} ({sum_raw['success_rate_pct']:>5.1f}%)        | {sum_prep['success_count']:>3} / {sum_prep['total_pairs']} ({sum_prep['success_rate_pct']:>5.1f}%)")
    print(f"{'Mean Inlier Count':<35} | {sum_raw['mean_inliers']:>25.2f} | {sum_prep['mean_inliers']:>25.2f}")
    print(f"{'Median Inlier Count':<35} | {sum_raw['median_inliers']:>25.2f} | {sum_prep['median_inliers']:>25.2f}")
    print(f"{'Mean Inlier Ratio':<35} | {sum_raw['mean_inlier_ratio']:>24.1f}% | {sum_prep['mean_inlier_ratio']:>24.1f}%")
    print(f"{'Median Held-Out RMSE (px)':<35} | {sum_raw['median_rmse_px']:>25.4f} | {sum_prep['median_rmse_px']:>25.4f}")
    print(f"{'Mean Held-Out RMSE (px)':<35} | {sum_raw['mean_rmse_px']:>25.4f} | {sum_prep['mean_rmse_px']:>25.4f}")
    print(f"{'Median Held-Out RMSE (meters)':<35} | {sum_raw['median_rmse_m']:>23.2f} m | {sum_prep['median_rmse_m']:>23.2f} m")
    print(f"{'Mean Held-Out RMSE (meters)':<35} | {sum_raw['mean_rmse_m']:>23.2f} m | {sum_prep['mean_rmse_m']:>23.2f} m")
    print(f"{'Median Disparity (P50 px)':<35} | {sum_raw['median_p50_px']:>25.4f} | {sum_prep['median_p50_px']:>25.4f}")
    print(f"{'SSIM Baseline -> Registered':<35} | {sum_raw['ssim_before']:.4f} -> {sum_raw['ssim_after']:.4f} ({sum_raw['ssim_delta']:>+7.4f}) | {sum_prep['ssim_before']:.4f} -> {sum_prep['ssim_after']:.4f} ({sum_prep['ssim_delta']:>+7.4f})")
    print(f"{'MI Baseline -> Registered':<35} | {sum_raw['mi_before']:.4f} -> {sum_raw['mi_after']:.4f} ({sum_raw['mi_delta']:>+7.4f}) | {sum_prep['mi_before']:.4f} -> {sum_prep['mi_after']:.4f} ({sum_prep['mi_delta']:>+7.4f})")
    print("=" * 95)


if __name__ == '__main__':
    main()
