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

try:
    from core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor, apply_clahe
    from core.multi_modal_adapter import SensorModalityNormalizer
    from core.pushbroom_geometry import CoarseDisplacementEstimator, PushbroomGeometryModel
    from core.scale_pyramid import ScalePyramidResampler
    from core.anms import adaptive_non_maximal_suppression
    from models.geo_loftr_lunar import LunarGeoLoFTR
    from models.panjika import Panjika
    from models.transformation import (
        RobustAffineEstimator,
        BSplineDeformationField,
        evaluate_held_out_registration,
        warp_image_affine,
    )
    from pipeline.evaluation import RegistrationEvaluator
except ImportError:
    from ..core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor, apply_clahe
    from ..core.multi_modal_adapter import SensorModalityNormalizer
    from ..core.pushbroom_geometry import CoarseDisplacementEstimator, PushbroomGeometryModel
    from ..core.scale_pyramid import ScalePyramidResampler
    from ..core.anms import adaptive_non_maximal_suppression
    from ..models.geo_loftr_lunar import LunarGeoLoFTR
    from ..models.panjika import Panjika
    from ..models.transformation import (
        RobustAffineEstimator,
        BSplineDeformationField,
        evaluate_held_out_registration,
        warp_image_affine,
    )
    from .evaluation import RegistrationEvaluator


class PanjikaRegistrationEngine:
    """
    Main registration engine executing the full Panjika pipeline.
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
        self.panjika_model = None
        base_dir = Path(__file__).resolve().parent.parent
        candidates = [
            base_dir / "weights" / "panjika_processed_finetuned.pt",
            base_dir / "weights" / "panjika_best.pt",
            Path("weights/panjika_processed_finetuned.pt"),
            Path("weights/panjika_best.pt"),
        ]
        ckpt_path = next((c for c in candidates if c.exists()), None)
        if ckpt_path is not None:
            try:
                self.panjika_model = Panjika(d_model=128, n_heads=4, num_layers=2).to(self.device)
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                self.panjika_model.load_state_dict(ckpt.get("model_state_dict", ckpt))
                self.panjika_model.eval()
                print(f"[Panjika] Loaded Panjika model from {ckpt_path.name}")
            except Exception as e:
                print(f"[Panjika WARNING] Failed to load Panjika: {e}")
                self.panjika_model = None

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

        t_ref_1ch = torch.from_numpy(small_ref).unsqueeze(0).unsqueeze(0).float().to(self.device)
        t_ref_3ch = t_ref_1ch.repeat(1, 3, 1, 1)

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
            t_src_1ch = torch.from_numpy(rot_src).unsqueeze(0).unsqueeze(0).float().to(self.device)

            with torch.no_grad():
                if self.panjika_model is not None:
                    t_src_3ch = t_src_1ch.repeat(1, 3, 1, 1)
                    out = self.panjika_model(t_src_3ch, t_ref_3ch)
                else:
                    out = self.geo_loftr(t_src_1ch, t_ref_1ch, use_pretrained_backbone=True)

            p0 = out["pts_A"].cpu().numpy()
            n_matches = len(p0)

            if n_matches > best_inliers:
                best_inliers = n_matches
                best_angle = angle

        return float(best_angle)

    def _compute_footprint_crop(
        self,
        shape_A: Tuple[int, ...],
        shape_B: Tuple[int, ...],
        cartesian_corners_A: Optional[Dict[str, Tuple[float, float]]] = None,
        ref_georef: Optional[Dict[str, Any]] = None,
        src_tiepoints: Optional[Tuple] = None,
        corners_A: Optional[Dict[str, Tuple[float, float]]] = None,
        corners_B: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[np.ndarray], float]:
        """
        Projects source moving raster (img_A) footprint onto reference raster (img_B)
        grid coordinates to compute local bounding box crop and coarse affine prior.
        """
        hA, wA = shape_A[:2]
        hB, wB = shape_B[:2]
        pts_A_corners = []
        pts_B_corners = []

        # Mode 1: Projected Cartesian Northing/Easting from XML + Ref GeoTIFF tiepoint/scale
        if cartesian_corners_A and ref_georef and "tiepoint" in ref_georef and "scale" in ref_georef:
            x0 = ref_georef["tiepoint"][3] if len(ref_georef["tiepoint"]) >= 5 else ref_georef["tiepoint"][0]
            y0 = ref_georef["tiepoint"][4] if len(ref_georef["tiepoint"]) >= 5 else ref_georef["tiepoint"][1]
            sx, sy = ref_georef["scale"][:2]

            corner_keys = ["UL", "UR", "LR", "LL"]
            for k in corner_keys:
                if k in cartesian_corners_A:
                    n, e = cartesian_corners_A[k]
                    col_ref = (e - x0) / sx
                    row_ref = (y0 - n) / sy
                    pts_B_corners.append((col_ref, row_ref))

            if src_tiepoints and corners_A and len(pts_B_corners) == 4:
                for k in corner_keys:
                    lat_k, lon_k = corners_A[k]
                    best_pt = (0.0, 0.0)
                    min_d = 1e9
                    for i in range(0, len(src_tiepoints), 6):
                        c_s, r_s, _, l_s, lt_s, _ = src_tiepoints[i:i+6]
                        d = (lat_k - lt_s)**2 + (lon_k - l_s)**2
                        if d < min_d:
                            min_d = d
                            best_pt = (c_s, r_s)
                    pts_A_corners.append(best_pt)
            elif len(pts_B_corners) == 4:
                pts_A_corners = [(wA, 0.0), (0.0, 0.0), (0.0, hA), (wA, hA)]

        # Mode 2: Direct GeoTIFF tiepoints in degrees (e.g. IIRS)
        elif src_tiepoints and ref_georef and "tiepoint" in ref_georef and "scale" in ref_georef:
            x0 = ref_georef["tiepoint"][3] if len(ref_georef["tiepoint"]) >= 5 else ref_georef["tiepoint"][0]
            y0 = ref_georef["tiepoint"][4] if len(ref_georef["tiepoint"]) >= 5 else ref_georef["tiepoint"][1]
            sx, sy = ref_georef["scale"][:2]
            for i in range(0, len(src_tiepoints), 6):
                c_s, r_s, _, lon_s, lat_s, _ = src_tiepoints[i:i+6]
                c_r = (lon_s - x0) / sx
                r_r = (y0 - lat_s) / sy
                pts_A_corners.append((c_s, r_s))
                pts_B_corners.append((c_r, r_r))

        if len(pts_B_corners) >= 3:
            cols = [p[0] for p in pts_B_corners]
            rows = [p[1] for p in pts_B_corners]
            span_c = max(cols) - min(cols)
            span_r = max(rows) - min(rows)
            pad = max(100, int(0.20 * max(span_c, span_r)))

            u_min = max(0, int(round(min(cols) - pad)))
            u_max = min(wB, int(round(max(cols) + pad)))
            v_min = max(0, int(round(min(rows) - pad)))
            v_max = min(hB, int(round(max(rows) + pad)))
            crop_bbox = (u_min, v_min, u_max, v_max)

            M_coarse = None
            nominal_rot = 0.0
            if len(pts_A_corners) >= 3 and len(pts_B_corners) >= 3:
                pts_A_arr = np.array(pts_A_corners, dtype=np.float32)
                pts_B_arr = np.array(pts_B_corners, dtype=np.float32)
                M_coarse, _ = cv2.estimateAffine2D(pts_A_arr, pts_B_arr)
                if M_coarse is not None:
                    nominal_rot = float(np.degrees(np.arctan2(M_coarse[1, 0], M_coarse[0, 0])))

            return crop_bbox, M_coarse, nominal_rot

        return None, None, 0.0

    def _match_tiled_pushbroom(
        self,
        norm_A: np.ndarray,
        norm_B: np.ndarray,
        M_coarse: np.ndarray,
        solar_vec_A: Optional[list] = None,
        solar_vec_B: Optional[list] = None,
        tile_len: int = 512,
        stride: int = 400,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Executes along-track tiled matching on elongated pushbroom swaths.
        Slices moving swath into overlapping blocks at native resolution,
        extracts candidate windows from reference image, and accumulates keypoints.
        """
        h_s, w_s = norm_A.shape
        all_pts_A = []
        all_pts_B = []
        all_conf = []

        M_rot = M_coarse[:2, :2]

        sv_A = torch.tensor(solar_vec_A or [0.5, 0.5, 0.5, 0.86], dtype=torch.float32, device=self.device).unsqueeze(0)
        sv_B = torch.tensor(solar_vec_B or [0.5, 0.5, 0.5, 0.86], dtype=torch.float32, device=self.device).unsqueeze(0)

        y_starts = list(range(0, h_s - tile_len + 1, stride))
        if y_starts and (h_s - (y_starts[-1] + tile_len)) > (tile_len // 2):
            y_starts.append(h_s - tile_len)

        for y0 in y_starts:
            src_patch = norm_A[y0 : y0 + tile_len, :]
            c_s = np.array([w_s / 2.0, y0 + tile_len / 2.0, 1.0], dtype=np.float32)
            c_r = M_coarse @ c_s

            c_r_x = float(c_r[0])
            c_r_y = float(c_r[1])

            half_win = 400
            rx0 = max(0, int(round(c_r_x - half_win)))
            rx1 = min(norm_B.shape[1], int(round(c_r_x + half_win)))
            ry0 = max(0, int(round(c_r_y - half_win)))
            ry1 = min(norm_B.shape[0], int(round(c_r_y + half_win)))

            if (rx1 - rx0) < 128 or (ry1 - ry0) < 128:
                continue

            ref_patch = norm_B[ry0:ry1, rx0:rx1]

            # Warp src_patch by rotation component of M_coarse
            h_p, w_p = src_patch.shape
            M_w = np.zeros((2, 3), dtype=np.float32)
            M_w[:2, :2] = M_rot
            M_w[:, 2] = np.array([w_p / 2.0, h_p / 2.0]) - M_rot @ np.array([w_p / 2.0, h_p / 2.0])
            src_patch_w = cv2.warpAffine(src_patch, M_w, (w_p, h_p), flags=cv2.INTER_LINEAR)

            pad_hA = (8 - (src_patch_w.shape[0] % 8)) % 8
            pad_wA = (8 - (src_patch_w.shape[1] % 8)) % 8
            pad_hB = (8 - (ref_patch.shape[0] % 8)) % 8
            pad_wB = (8 - (ref_patch.shape[1] % 8)) % 8
            if pad_hA > 0 or pad_wA > 0:
                src_patch_w = np.pad(src_patch_w, ((0, pad_hA), (0, pad_wA)), mode="reflect")
            if pad_hB > 0 or pad_wB > 0:
                ref_patch = np.pad(ref_patch, ((0, pad_hB), (0, pad_wB)), mode="reflect")

            enh_A = apply_clahe(src_patch_w)
            enh_B = apply_clahe(ref_patch)
            pc_A = self.pc_extractor.compute(enh_A)
            pc_B = self.pc_extractor.compute(enh_B)
            g_A = np.clip(np.sqrt(cv2.Sobel(enh_A, cv2.CV_32F, 1, 0)**2 + cv2.Sobel(enh_A, cv2.CV_32F, 0, 1)**2), 0, 1)
            g_B = np.clip(np.sqrt(cv2.Sobel(enh_B, cv2.CV_32F, 1, 0)**2 + cv2.Sobel(enh_B, cv2.CV_32F, 0, 1)**2), 0, 1)

            t_A = torch.from_numpy(np.stack([enh_A, pc_A, g_A], axis=0)).unsqueeze(0).float().to(self.device)
            t_B = torch.from_numpy(np.stack([enh_B, pc_B, g_B], axis=0)).unsqueeze(0).float().to(self.device)

            with torch.no_grad():
                if self.panjika_model is not None:
                    out = self.panjika_model(t_A, t_B, sv_A, sv_B)
                else:
                    out = self.geo_loftr(t_A[:, :1], t_B[:, :1], sv_A, sv_B, use_pretrained_backbone=True)

            pA = out["pts_A"].cpu().numpy()
            pB = out["pts_B"].cpu().numpy()
            conf = out["confidence"].cpu().numpy()

            if len(pA) >= 2:
                M_w_inv = cv2.invertAffineTransform(M_w)
                pA_h = np.hstack([pA, np.ones((len(pA), 1))])
                pA_orig = (M_w_inv @ pA_h.T).T

                pA_glob = np.copy(pA_orig)
                pA_glob[:, 1] += y0

                pB_glob = np.copy(pB)
                pB_glob[:, 0] += rx0
                pB_glob[:, 1] += ry0

                all_pts_A.append(pA_glob)
                all_pts_B.append(pB_glob)
                all_conf.append(conf)

        if all_pts_A:
            return np.vstack(all_pts_A), np.vstack(all_pts_B), np.concatenate(all_conf)
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    def register_pair(
        self,
        img_A: np.ndarray,
        img_B: np.ndarray,
        sensor_A: str = "OHRC",
        sensor_B: str = "LRO_NAC",
        gsd_A: float = 0.25,
        gsd_B: float = 0.5,
        corners_A: Optional[Dict[str, Tuple[float, float]]] = None,
        corners_B: Optional[Dict[str, Tuple[float, float]]] = None,
        cartesian_corners_A: Optional[Dict[str, Tuple[float, float]]] = None,
        ref_georef: Optional[Dict[str, Any]] = None,
        src_tiepoints: Optional[Tuple] = None,
        initial_rot_deg: Optional[float] = None,
        solar_vec_A: Optional[list] = None,
        solar_vec_B: Optional[list] = None,
        target_uniform_points: int = 500,
        max_matching_dim: int = 1024,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Registers source moving image (img_A) to reference image (img_B).
        Includes strict radiometric degeneracy gating (pitch black/saturated white),
        coordinate footprint windowing, and along-track tiled matching.
        """
        # Step 0: Check Coordinate Overlap
        if corners_A is not None and corners_B is not None and corners_A != corners_B:
            overlap = PushbroomGeometryModel.compute_footprint_overlap(corners_A, corners_B)
            if overlap.get("has_coordinates") and not overlap.get("is_overlapping", True):
                return {
                    "status": "rejected_disjoint_coordinates",
                    "reason": f"Disjoint coordinates detected: {overlap.get('reason')}",
                    "overlap_ratio": float(overlap.get("overlap_ratio", 0.0)),
                    "total_matches": 0,
                    "uniform_matches": 0,
                    "inlier_count": 0,
                    "inlier_ratio": 0.0,
                    "affine_matrix": None,
                    "held_out_validation": {"status": "rejected_disjoint_coordinates"},
                }

        # Step 1: Modality Normalization & Enhancement
        norm_res_A = self.modality_norm.process_input(img_A, sensor_A, gsd_A)
        norm_res_B = self.modality_norm.process_input(img_B, sensor_B, gsd_B)

        # Radiometric Degeneracy Gate (Pitch Black / Saturated White / Flat Entropy)
        if norm_res_A.get("is_degenerate") or norm_res_B.get("is_degenerate"):
            reason_A = norm_res_A.get("degeneracy", {}).get("reason", "")
            reason_B = norm_res_B.get("degeneracy", {}).get("reason", "")
            degen_msg = f"Moving Source: {reason_A} | Master Reference: {reason_B}"
            return {
                "status": "rejected_degenerate_radiometry",
                "reason": degen_msg,
                "source_degeneracy": norm_res_A.get("degeneracy", {}),
                "reference_degeneracy": norm_res_B.get("degeneracy", {}),
                "total_matches": 0,
                "uniform_matches": 0,
                "inlier_count": 0,
                "inlier_ratio": 0.0,
                "affine_matrix": None,
                "held_out_validation": {"status": "rejected_degenerate_radiometry", "reason": degen_msg},
            }

        norm_A = norm_res_A["image"]
        norm_B = norm_res_B["image"]

        # Step 2: Compute Footprint Windowing and Coarse Prior
        crop_bbox, M_coarse, nominal_rot = self._compute_footprint_crop(
            norm_A.shape,
            norm_B.shape,
            cartesian_corners_A=cartesian_corners_A,
            ref_georef=ref_georef,
            src_tiepoints=src_tiepoints,
            corners_A=corners_A,
            corners_B=corners_B,
        )

        is_elongated = (norm_A.shape[0] / max(1, norm_A.shape[1]) > 2.0) and (norm_A.shape[0] > 1200)

        # Step 3: Branch Matching Strategy
        if is_elongated and M_coarse is not None:
            # High-resolution Along-Track Tiled Matching
            pts_A_orig, pts_B_orig, raw_conf = self._match_tiled_pushbroom(
                norm_A,
                norm_B,
                M_coarse,
                solar_vec_A=solar_vec_A,
                solar_vec_B=solar_vec_B,
                tile_len=512,
                stride=200,
            )
            best_angle = nominal_rot
            matching_gsd = min(gsd_A, gsd_B)
        else:
            # Single-pass Matching with Coordinate-Guided Search Window if available
            offset_B_x, offset_B_y = 0, 0
            if crop_bbox is not None:
                u0, v0, u1, v1 = crop_bbox
                ref_search = norm_B[v0:v1, u0:u1]
                offset_B_x, offset_B_y = u0, v0
            else:
                ref_search = norm_B

            enh_A = apply_clahe(norm_A)
            enh_B = apply_clahe(ref_search)

            matching_gsd = self.scale_resampler.get_common_matching_gsd(gsd_A, gsd_B)
            res_A, scale_A = self.scale_resampler.resample_to_target_gsd(enh_A, gsd_A, matching_gsd)
            res_B, scale_B = self.scale_resampler.resample_to_target_gsd(enh_B, gsd_B, matching_gsd)

            fit_scale_A = min(1.0, max_matching_dim / float(max(res_A.shape)))
            fit_scale_B = min(1.0, max_matching_dim / float(max(res_B.shape)))

            match_A = cv2.resize(res_A, (int(round(res_A.shape[1] * fit_scale_A)), int(round(res_A.shape[0] * fit_scale_A))), interpolation=cv2.INTER_AREA) if fit_scale_A < 1.0 else res_A
            match_B = cv2.resize(res_B, (int(round(res_B.shape[1] * fit_scale_B)), int(round(res_B.shape[0] * fit_scale_B))), interpolation=cv2.INTER_AREA) if fit_scale_B < 1.0 else res_B
            total_scale_A = scale_A * fit_scale_A
            total_scale_B = scale_B * fit_scale_B

            init_rot = initial_rot_deg if initial_rot_deg is not None else nominal_rot
            search_range = 30.0 if (initial_rot_deg is not None or nominal_rot != 0.0) else 180.0
            best_angle = self.find_best_orientation(match_A, match_B, initial_rot_deg=init_rot, search_range_deg=search_range)

            hA, wA = match_A.shape
            hB, wB = match_B.shape
            center_A = (wA / 2.0, hA / 2.0)
            M_pre = cv2.getRotationMatrix2D(center_A, best_angle, 1.0)
            match_A_rot = cv2.warpAffine(match_A, M_pre, (wA, hA), flags=cv2.INTER_LINEAR)

            pad_hA = (8 - (hA % 8)) % 8
            pad_wA = (8 - (wA % 8)) % 8
            pad_hB = (8 - (hB % 8)) % 8
            pad_wB = (8 - (wB % 8)) % 8
            if pad_hA > 0 or pad_wA > 0: match_A_rot = np.pad(match_A_rot, ((0, pad_hA), (0, pad_wA)), mode="reflect")
            if pad_hB > 0 or pad_wB > 0: match_B = np.pad(match_B, ((0, pad_hB), (0, pad_wB)), mode="reflect")

            sv_A = torch.tensor(solar_vec_A or [0.5, 0.5, 0.5, 0.86], dtype=torch.float32, device=self.device).unsqueeze(0)
            sv_B = torch.tensor(solar_vec_B or [0.5, 0.5, 0.5, 0.86], dtype=torch.float32, device=self.device).unsqueeze(0)

            if self.panjika_model is not None:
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
                    loftr_out = self.panjika_model(t_A, t_B, sv_A, sv_B)
            else:
                t_A = torch.from_numpy(match_A_rot).unsqueeze(0).unsqueeze(0).float().to(self.device)
                t_B = torch.from_numpy(match_B).unsqueeze(0).unsqueeze(0).float().to(self.device)
                with torch.no_grad():
                    loftr_out = self.geo_loftr(t_A, t_B, sv_A, sv_B, use_pretrained_backbone=True)

            pts_rot_A = loftr_out["pts_A"].cpu().numpy()
            pts_B_matched = loftr_out["pts_B"].cpu().numpy()
            raw_conf = loftr_out["confidence"].cpu().numpy()

            if len(pts_rot_A) >= 4:
                M_pre_inv = cv2.invertAffineTransform(M_pre)
                pts_rot_homo = np.hstack([pts_rot_A, np.ones((len(pts_rot_A), 1))])
                pts_A_matched = (M_pre_inv @ pts_rot_homo.T).T
            else:
                pts_A_matched = pts_rot_A

            # Scale match points back to original pixel frames
            pts_A_orig = pts_A_matched / max(1e-6, total_scale_A)
            pts_B_orig = (pts_B_matched / max(1e-6, total_scale_B))
            pts_B_orig[:, 0] += offset_B_x
            pts_B_orig[:, 1] += offset_B_y

        # Step 4: Enforce Uniform Spatial Distribution via ANMS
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

        # Step 5: Fit Physically Constrained Transformation (Similarity & Bounded Affine)
        expected_scale = float(gsd_A / max(1e-6, gsd_B))
        affine_mat, inlier_mask, affine_stats = self.affine_estimator.fit(
            pts_A_uniform, pts_B_uniform, expected_scale_ratio=expected_scale
        )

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
            "scale_x": affine_stats.get("scale_x"),
            "scale_y": affine_stats.get("scale_y"),
            "transform_type": affine_stats.get("transform_type", "none"),
            "degrees_of_freedom": affine_stats.get("degrees_of_freedom", 0),
            "is_statistically_constrained": affine_stats.get("is_statistically_constrained", False),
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
