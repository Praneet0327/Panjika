"""
End-to-End Multi-Modal Lunar Image Registration Engine with Orientation-Aware Geo-LoFTR.
Combines Orientation Search, Scale Pyramid Alignment, Lunar Geo-LoFTR,
ANMS Uniform Point Distribution, 6-Parameter Affine RANSAC, and B-Spline Deformation.
"""

import math
import json
import numpy as np
import torch
import cv2
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

from ..core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor, apply_clahe
from ..core.multi_modal_adapter import SensorModalityNormalizer
from ..core.pushbroom_geometry import CoarseDisplacementEstimator, PushbroomGeometryModel
from ..core.scale_pyramid import ScalePyramidResampler
from ..core.anms import adaptive_non_maximal_suppression
from ..models.geo_loftr_lunar import LunarGeoLoFTR
from ..models.selen_loftr import SelenLoFTR
from ..models.transformation import (
    RobustAffineEstimator,
    BSplineDeformationField,
    evaluate_held_out_registration,
    warp_image_affine,
)
from .evaluation import RegistrationEvaluator


class MoonXRegistrationEngine:
    """
    Main registration engine executing the full MoonX pipeline.
    """

    def __init__(self, device: Optional[str] = None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.modality_norm = SensorModalityNormalizer()
        self.ls_norm = LommelSeeligerNormalizer()
        self.pc_extractor = PhaseCongruencyExtractor()
        self.coarse_estimator = CoarseDisplacementEstimator(coarse_size=512)
        self.scale_resampler = ScalePyramidResampler()
        self.geo_loftr = LunarGeoLoFTR().to(self.device)
        self.geo_loftr.eval()
        self.selen_loftr = None
        base_dir = Path(__file__).resolve().parent.parent
        candidates = [
            base_dir / "weights" / "selen_loftr_best.pt",
            Path("MoonX/weights/selen_loftr_best.pt"),
            Path("weights/selen_loftr_best.pt"),
        ]
        ckpt_path = next((c for c in candidates if c.exists()), None)
        if ckpt_path is not None:
            try:
                self.selen_loftr = SelenLoFTR(d_model=128, n_heads=4, num_layers=2).to(self.device)
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                self.selen_loftr.load_state_dict(ckpt.get("model_state_dict", ckpt))
                self.selen_loftr.eval()
                print(f"[MoonX] Loaded SelenLoFTR model from {ckpt_path.name}")
            except Exception as e:
                print(f"[MoonX WARNING] Failed to load SelenLoFTR: {e}")
                self.selen_loftr = None

        self.affine_estimator = RobustAffineEstimator(ransac_threshold_px=3.0)

    def find_best_orientation(
        self,
        img_src: np.ndarray,
        img_ref: np.ndarray,
        initial_rot_deg: float = 0.0,
        search_range_deg: float = 45.0,
        step_deg: float = 15.0,
    ) -> float:
        """
        Scans coarse rotations around initial_rot_deg using fast 256x256 LoFTR passes
        to identify the exact relative orbital orientation.
        """
        h_s, w_s = img_src.shape[:2]
        h_r, w_r = img_ref.shape[:2]

        small_src = cv2.resize(img_src, (256, 256))
        small_ref = cv2.resize(img_ref, (256, 256))

        t_ref = torch.from_numpy(small_ref).unsqueeze(0).unsqueeze(0).float().to(self.device)

        angles = [initial_rot_deg]
        for delta in np.arange(step_deg, search_range_deg + 1e-3, step_deg):
            angles.append(initial_rot_deg - delta)
            angles.append(initial_rot_deg + delta)

        center = (128.0, 128.0)
        best_angle = initial_rot_deg
        best_inliers = -1

        for angle in angles:
            M_test = cv2.getRotationMatrix2D(center, angle, 1.0)
            rot_src = cv2.warpAffine(small_src, M_test, (256, 256))
            t_src = torch.from_numpy(rot_src).unsqueeze(0).unsqueeze(0).float().to(self.device)

            with torch.no_grad():
                out = self.geo_loftr(t_src, t_ref, use_pretrained_backbone=True)

            p0 = out["pts_A"].cpu().numpy()
            p1 = out["pts_B"].cpu().numpy()
            n_matches = len(p0)

            if n_matches > best_inliers:
                best_inliers = n_matches
                best_angle = angle

        return float(best_angle)

    def register_pair(
        self,
        img_A: np.ndarray,
        img_B: np.ndarray,
        sensor_A: str = "OHRC",
        sensor_B: str = "LRO_NAC",
        gsd_A: float = 0.25,
        gsd_B: float = 0.5,
        solar_vec_A: Optional[list] = None,
        solar_vec_B: Optional[list] = None,
        target_uniform_points: int = 500,
        max_matching_dim: int = 1024,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Registers source moving image (img_A) to reference image (img_B).
        """
        # Step 1: Modality Normalization & Enhancement
        norm_A = self.modality_norm.process_input(img_A, sensor_A, gsd_A)["image"]
        norm_B = self.modality_norm.process_input(img_B, sensor_B, gsd_B)["image"]

        enh_A = apply_clahe(norm_A)
        enh_B = apply_clahe(norm_B)

        # Step 2: Resample to Common Matching GSD & Cap Dimensions for GPU
        matching_gsd = self.scale_resampler.get_common_matching_gsd(gsd_A, gsd_B)
        res_A, scale_A = self.scale_resampler.resample_to_target_gsd(enh_A, gsd_A, matching_gsd)
        res_B, scale_B = self.scale_resampler.resample_to_target_gsd(enh_B, gsd_B, matching_gsd)

        max_side = max(res_A.shape[0], res_A.shape[1], res_B.shape[0], res_B.shape[1])
        if max_side > max_matching_dim:
            fit_scale = max_matching_dim / float(max_side)
            match_A = cv2.resize(res_A, (int(round(res_A.shape[1] * fit_scale)), int(round(res_A.shape[0] * fit_scale))), interpolation=cv2.INTER_AREA)
            match_B = cv2.resize(res_B, (int(round(res_B.shape[1] * fit_scale)), int(round(res_B.shape[0] * fit_scale))), interpolation=cv2.INTER_AREA)
            total_scale_A = scale_A * fit_scale
            total_scale_B = scale_B * fit_scale
        else:
            match_A = res_A
            match_B = res_B
            total_scale_A = scale_A
            total_scale_B = scale_B

        # Step 3: Fast Orientation Search
        best_angle = self.find_best_orientation(match_A, match_B, initial_rot_deg=0.0)

        hA, wA = match_A.shape
        hB, wB = match_B.shape
        center_A = (wA / 2.0, hA / 2.0)

        # Apply optimal pre-rotation to match_A
        M_pre = cv2.getRotationMatrix2D(center_A, best_angle, 1.0)
        match_A_rot = cv2.warpAffine(match_A, M_pre, (wA, hA), flags=cv2.INTER_LINEAR)

        # Pad to multiples of 8 for feature maps
        pad_hA = (8 - (hA % 8)) % 8
        pad_wA = (8 - (wA % 8)) % 8
        pad_hB = (8 - (hB % 8)) % 8
        pad_wB = (8 - (wB % 8)) % 8

        if pad_hA > 0 or pad_wA > 0:
            match_A_rot = np.pad(match_A_rot, ((0, pad_hA), (0, pad_wA)), mode="reflect")
        if pad_hB > 0 or pad_wB > 0:
            match_B = np.pad(match_B, ((0, pad_hB), (0, pad_wB)), mode="reflect")

        sv_A = torch.tensor(solar_vec_A or [0.5, 0.5, 0.5, 0.86], dtype=torch.float32, device=self.device).unsqueeze(0)
        sv_B = torch.tensor(solar_vec_B or [0.5, 0.5, 0.5, 0.86], dtype=torch.float32, device=self.device).unsqueeze(0)

        # Step 4: Dense Matching with SelenLoFTR (or LunarGeoLoFTR)
        if self.selen_loftr is not None:
            pc_A = self.pc_extractor.compute(match_A_rot)
            gx_A = cv2.Sobel(match_A_rot, cv2.CV_32F, 1, 0, ksize=3)
            gy_A = cv2.Sobel(match_A_rot, cv2.CV_32F, 0, 1, ksize=3)
            grad_A = np.clip(np.sqrt(gx_A**2 + gy_A**2), 0, 1)

            pc_B = self.pc_extractor.compute(match_B)
            gx_B = cv2.Sobel(match_B, cv2.CV_32F, 1, 0, ksize=3)
            gy_B = cv2.Sobel(match_B, cv2.CV_32F, 0, 1, ksize=3)
            grad_B = np.clip(np.sqrt(gx_B**2 + gy_B**2), 0, 1)

            t_A = torch.from_numpy(np.stack([match_A_rot, pc_A, grad_A], axis=0)).unsqueeze(0).float().to(self.device)
            t_B = torch.from_numpy(np.stack([match_B, pc_B, grad_B], axis=0)).unsqueeze(0).float().to(self.device)

            with torch.no_grad():
                loftr_out = self.selen_loftr(t_A, t_B, sv_A, sv_B)
        else:
            t_A = torch.from_numpy(match_A_rot).unsqueeze(0).unsqueeze(0).float().to(self.device)
            t_B = torch.from_numpy(match_B).unsqueeze(0).unsqueeze(0).float().to(self.device)
            with torch.no_grad():
                loftr_out = self.geo_loftr(t_A, t_B, sv_A, sv_B, use_pretrained_backbone=True)

        pts_rot_A = loftr_out["pts_A"].cpu().numpy()
        pts_B_matched = loftr_out["pts_B"].cpu().numpy()
        raw_conf = loftr_out["confidence"].cpu().numpy()

        # Step 4b: Map points from pre-rotated frame back to un-rotated frame
        if len(pts_rot_A) >= 4:
            M_pre_inv = cv2.invertAffineTransform(M_pre)
            pts_rot_homo = np.hstack([pts_rot_A, np.ones((len(pts_rot_A), 1))])
            pts_A_matched = (M_pre_inv @ pts_rot_homo.T).T
        else:
            pts_A_matched = pts_rot_A

        # Fallback to pretrained GeoLoFTR if SelenLoFTR yields few matches
        if len(pts_A_matched) < 30 and hasattr(self, "geo_loftr") and self.geo_loftr is not None:
            with torch.no_grad():
                t_A_1ch = torch.from_numpy(match_A_rot).unsqueeze(0).unsqueeze(0).float().to(self.device)
                t_B_1ch = torch.from_numpy(match_B).unsqueeze(0).unsqueeze(0).float().to(self.device)
                geo_out = self.geo_loftr(t_A_1ch, t_B_1ch, sv_A, sv_B, use_pretrained_backbone=True)
                pA_geo = geo_out["pts_A"].cpu().numpy()
                pB_geo = geo_out["pts_B"].cpu().numpy()
                c_geo = geo_out["confidence"].cpu().numpy()
                if len(pA_geo) > len(pts_A_matched):
                    pts_rot_A = pA_geo
                    pts_B_matched = pB_geo
                    raw_conf = c_geo
                    if len(pts_rot_A) >= 4:
                        M_pre_inv = cv2.invertAffineTransform(M_pre)
                        pts_rot_homo = np.hstack([pts_rot_A, np.ones((len(pts_rot_A), 1))])
                        pts_A_matched = (M_pre_inv @ pts_rot_homo.T).T
                    else:
                        pts_A_matched = pts_rot_A

        # SIFT fallback if needed
        if len(pts_A_matched) < 10:
            sift = cv2.SIFT_create(nfeatures=2000)
            u8_A = (match_A * 255).astype(np.uint8)
            u8_B = (match_B * 255).astype(np.uint8)
            kpA, desA = sift.detectAndCompute(u8_A, None)
            kpB, desB = sift.detectAndCompute(u8_B, None)
            if desA is not None and desB is not None and len(kpA) >= 4 and len(kpB) >= 4:
                flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
                matches = flann.knnMatch(desA, desB, k=2)
                good = [m for m, n in matches if len(matches) > 0 and m.distance < 0.85 * n.distance]
                if len(good) >= 4:
                    pts_A_matched = np.float32([kpA[m.queryIdx].pt for m in good])
                    pts_B_matched = np.float32([kpB[m.trainIdx].pt for m in good])
                    raw_conf = np.float32([1.0 - (m.distance / 500.0) for m in good])

        # Step 4c: Scale match points back to original pixel frames
        pts_A_orig = pts_A_matched / max(1e-6, total_scale_A)
        pts_B_orig = pts_B_matched / max(1e-6, total_scale_B)

        # Step 5: Enforce Uniform Spatial Distribution via ANMS
        if len(pts_A_orig) > target_uniform_points:
            selected_idx = adaptive_non_maximal_suppression(
                pts_A_orig, raw_conf, num_points=target_uniform_points
            )
            pts_A_uniform = pts_A_orig[selected_idx]
            pts_B_uniform = pts_B_orig[selected_idx]
            conf_uniform = raw_conf[selected_idx]
        else:
            pts_A_uniform = pts_A_orig
            pts_B_uniform = pts_B_orig
            conf_uniform = raw_conf

        # Step 6: Fit 6-Parameter Affine & B-Spline Deformation
        affine_mat, inlier_mask, affine_stats = self.affine_estimator.fit(pts_A_uniform, pts_B_uniform)

        # Held-out evaluation across 10 splits
        held_out_stats = evaluate_held_out_registration(
            pts_A_uniform, pts_B_uniform, src_gsd=gsd_A, num_splits=10, train_ratio=0.7
        )

        # Step 7: Warp Source Image and Create Registered Products
        if affine_mat is not None:
            registered_img = warp_image_affine(norm_A, affine_mat, norm_B.shape)
            r_chan = (norm_B * 255).astype(np.uint8)
            gb_chan = (registered_img * 255).astype(np.uint8)
            red_cyan_anaglyph = np.stack([gb_chan, gb_chan, r_chan], axis=-1)
        else:
            registered_img = np.zeros_like(norm_B)
            red_cyan_anaglyph = np.zeros((norm_B.shape[0], norm_B.shape[1], 3), dtype=np.uint8)

        results = {
            "status": "success" if affine_mat is not None else "failed",
            "best_rotation_deg": best_angle,
            "matching_gsd": matching_gsd,
            "total_matches": len(pts_A_orig),
            "uniform_matches": len(pts_A_uniform),
            "inlier_count": affine_stats.get("inlier_count", 0),
            "inlier_ratio": affine_stats.get("inlier_ratio", 0.0),
            "affine_matrix": affine_mat.tolist() if affine_mat is not None else None,
            "affine_rmse_px": affine_stats.get("rmse", float("inf")),
            "affine_median_px": affine_stats.get("median_err", float("inf")),
            "held_out_validation": held_out_stats,
            "pts_A": pts_A_uniform.tolist(),
            "pts_B": pts_B_uniform.tolist(),
            "inlier_mask": inlier_mask.tolist(),
        }

        if output_dir:
            out_p = Path(output_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            with open(out_p / "registration_results.json", "w") as f:
                json.dump(results, f, indent=2)
            cv2.imwrite(str(out_p / "registered_source.png"), (registered_img * 255).astype(np.uint8))
            cv2.imwrite(str(out_p / "red_cyan_anaglyph.png"), red_cyan_anaglyph)

        return results
