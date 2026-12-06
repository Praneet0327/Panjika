"""
Panjika Annotated Dataset Loader & Ground-Truth Evaluator.
Handles the 24 curated and ground-truth annotated lunar pairs across 4 sensor strata:
  1. Chandrayaan-2 TMC-2 vs LRO NAC
  2. Chandrayaan-2 TMC-2 vs SELENE TC (Kaguya)
  3. Chandrayaan-2 IIRS vs LRO NAC
  4. Chandrayaan-2 IIRS vs SELENE MI (Kaguya)
Supports all multi-scale footprints (scale_1km, scale_2km, scale_5km, scale_10km),
native radiometric .npy floating-point arrays, 400x400 normalized preview rasters,
and sub-pixel manual ground-truth control points for ISRO PS 26166 verification.
"""

import os
import io
import json
import math
import hashlib
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple, Union

import numpy as np
import cv2


class PanjikaAnnotatedDataset:
    """
    Manager for the Panjika Annotated Dataset containing 24 multi-modal ground-truth pairs.
    """

    def __init__(self, root_dir: Optional[Union[str, Path]] = None, require_exists: bool = True):
        if root_dir is None:
            env_dir = os.environ.get("PANJIKA_DATASET_DIR")
            candidates = []
            if env_dir:
                candidates.append(Path(env_dir))
            candidates.extend([
                Path(__file__).resolve().parent.parent.parent / "Panjika Annotated Dataset",
                Path(__file__).resolve().parent.parent.parent / "MoonX Annotated Dataset",
                Path(__file__).resolve().parent.parent / "Panjika Annotated Dataset",
                Path(__file__).resolve().parent / "Panjika Annotated Dataset",
                Path(__file__).resolve().parent / "MoonX Annotated Dataset",
                Path(r"C:\Users\prane\Desktop\Selenographia\Panjika Annotated Dataset"),
                Path(r"C:\Users\prane\Desktop\Selenographia\MoonX Annotated Dataset"),
            ])
            for cand in candidates:
                if cand.exists():
                    root_dir = cand
                    break

        self.pairs_index: Dict[str, Dict[str, Any]] = {}
        self.hash_to_pair: Dict[str, Dict[str, Any]] = {}

        if root_dir is None or not Path(root_dir).exists():
            if require_exists:
                raise FileNotFoundError(f"Could not find Panjika Annotated Dataset directory at {root_dir}")
            self.root_dir = None
            self.available = False
            return

        self.root_dir = Path(root_dir)
        self.available = True
        self._build_index()

    def _build_index(self):
        """Discovers and parses metadata for all pairs and scales."""
        pair_dirs = sorted([p for p in self.root_dir.iterdir() if p.is_dir()])
        for p_dir in pair_dirs:
            meta_path = p_dir / "metadata.json"
            if not meta_path.exists():
                continue

            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                continue

            spot_id = p_dir.name
            short_id = spot_id.split("_")[0] + "_" + spot_id.split("_")[1]  # e.g. pair_00000

            ref_prod_id = meta.get("reference_product_id", "")
            src_prod_id = meta.get("source_product_id", "")
            prods = meta.get("products", {})
            ref_prod = prods.get(ref_prod_id, {})
            src_prod = prods.get(src_prod_id, {})

            # Parse ground truth control points per scale
            gt_by_scale = {}
            for gt_file in p_dir.glob("control_points_gt_*.json"):
                try:
                    with open(gt_file, "r", encoding="utf-8") as gf:
                        gt_data = json.load(gf)
                    sc = gt_data.get("annotated_scale", "")
                    gt_by_scale[sc] = {
                        "filename": gt_file.name,
                        "file_path": str(gt_file),
                        "num_control_points": gt_data.get("annotation", {}).get("num_control_points", 0),
                        "spatial_grid_zones_covered": gt_data.get("annotation", {}).get("spatial_grid_zones_covered", 0),
                        "control_points": gt_data.get("annotation", {}).get("control_points", []),
                        "affine_model_matrix": gt_data.get("diagnostics", {}).get("affine_model_matrix", None),
                        "affine_rmse": gt_data.get("diagnostics", {}).get("affine_model_fit_residual_rmse_px", None),
                        "ransac_inliers": gt_data.get("diagnostics", {}).get("ransac_affine_inliers_count", None),
                    }
                except Exception:
                    pass

            # Detect available scales
            scales_info = {}
            for scale_dir in [d for d in p_dir.iterdir() if d.is_dir()]:
                sc_name = scale_dir.name
                src_sc = src_prod.get("scales", {}).get(sc_name, {})
                ref_sc = ref_prod.get("scales", {}).get(sc_name, {})

                src_raw = scale_dir / src_sc.get("raw_file", "")
                src_png = scale_dir / src_sc.get("preview_file", "")
                ref_raw = scale_dir / ref_sc.get("raw_file", "")
                ref_png = scale_dir / ref_sc.get("preview_file", "")

                scales_info[sc_name] = {
                    "dir_path": str(scale_dir),
                    "src_raw": str(src_raw) if src_raw.exists() else None,
                    "src_png": str(src_png) if src_png.exists() else None,
                    "ref_raw": str(ref_raw) if ref_raw.exists() else None,
                    "ref_png": str(ref_png) if ref_png.exists() else None,
                    "src_shape": src_sc.get("shape", None),
                    "ref_shape": ref_sc.get("shape", None),
                    "grid_res_m": src_sc.get("grid_res_m", 5.0),
                    "has_gt": sc_name in gt_by_scale,
                }

            record = {
                "spot_id": spot_id,
                "short_id": short_id,
                "dir_path": str(p_dir),
                "stratum": meta.get("stratum", "Unknown"),
                "center_lat": float(meta.get("center_lat", 0.0)),
                "center_lon": float(meta.get("center_lon", 0.0)),
                "spatial_region": meta.get("spatial_region", ""),
                "dataset_split": meta.get("dataset_split", "train"),
                "source": {
                    "sensor": src_prod.get("sensor", "CH2_TMC2"),
                    "product_id": src_prod_id,
                    "native_res_m": float(src_prod.get("native_res_m", 5.0)),
                    "sun_azimuth": float(src_prod.get("sun_azimuth", 0.0)),
                    "sun_elevation": float(src_prod.get("sun_elevation", 45.0)),
                    "incidence_angle": float(src_prod.get("incidence_angle", 45.0)),
                },
                "reference": {
                    "sensor": ref_prod.get("sensor", "LRO_NAC"),
                    "product_id": ref_prod_id,
                    "native_res_m": float(ref_prod.get("native_res_m", 1.0)),
                    "sun_azimuth": float(ref_prod.get("sun_azimuth", 0.0)),
                    "sun_elevation": float(ref_prod.get("sun_elevation", 45.0)),
                    "incidence_angle": float(ref_prod.get("incidence_angle", 45.0)),
                },
                "scales": scales_info,
                "ground_truth": gt_by_scale,
            }

            self.pairs_index[spot_id] = record
            self.pairs_index[short_id] = record

    def list_pairs(self, stratum_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns list of unique pair records, optionally filtered by stratum."""
        seen = set()
        res = []
        for pid, pdata in self.pairs_index.items():
            sid = pdata["spot_id"]
            if sid in seen:
                continue
            seen.add(sid)
            if stratum_filter and stratum_filter.lower() not in pdata["stratum"].lower():
                continue
            res.append(pdata)
        return res

    def get_pair(self, pair_key: str) -> Optional[Dict[str, Any]]:
        """Gets a pair record by full spot_id or short pair_00000 id."""
        return self.pairs_index.get(pair_key)

    def load_pair_images(
        self,
        pair_key: str,
        scale: Optional[str] = None,
        use_raw_npy: bool = False,
        target_size: Tuple[int, int] = (512, 512),
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Loads source and reference images for a given pair and scale.
        Normalizes and resizes to target_size (default 512x512).
        Returns (source_arr, reference_arr, pair_metadata).
        """
        pair_info = self.get_pair(pair_key)
        if pair_info is None:
            raise KeyError(f"Pair '{pair_key}' not found in Panjika Annotated Dataset.")

        scales = pair_info["scales"]
        if scale is None or scale not in scales:
            scale = list(scales.keys())[0]

        sc_info = scales[scale]
        src_path = sc_info["src_raw"] if use_raw_npy and sc_info["src_raw"] else sc_info["src_png"]
        ref_path = sc_info["ref_raw"] if use_raw_npy and sc_info["ref_raw"] else sc_info["ref_png"]

        if src_path is None or ref_path is None:
            raise FileNotFoundError(f"Missing images for {pair_key} at {scale}")

        # Load Source
        if src_path.endswith(".npy"):
            s_arr = np.load(src_path).astype(np.float32)
        else:
            s_arr = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

        # Load Reference
        if ref_path.endswith(".npy"):
            r_arr = np.load(ref_path).astype(np.float32)
        else:
            r_arr = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

        s_arr = np.nan_to_num(s_arr, nan=float(np.nanmedian(s_arr) if not np.isnan(s_arr).all() else 0.0))
        r_arr = np.nan_to_num(r_arr, nan=float(np.nanmedian(r_arr) if not np.isnan(r_arr).all() else 0.0))

        orig_s_shape = s_arr.shape
        orig_r_shape = r_arr.shape

        if target_size is not None:
            if s_arr.shape != target_size:
                s_arr = cv2.resize(s_arr, target_size, interpolation=cv2.INTER_LINEAR)
            if r_arr.shape != target_size:
                r_arr = cv2.resize(r_arr, target_size, interpolation=cv2.INTER_LINEAR)

        meta_out = {
            "spot_id": pair_info["spot_id"],
            "short_id": pair_info["short_id"],
            "stratum": pair_info["stratum"],
            "scale": scale,
            "center_lat": pair_info["center_lat"],
            "center_lon": pair_info["center_lon"],
            "spatial_region": pair_info["spatial_region"],
            "source_sensor": pair_info["source"]["sensor"],
            "reference_sensor": pair_info["reference"]["sensor"],
            "source_res_m": pair_info["source"]["native_res_m"],
            "reference_res_m": pair_info["reference"]["native_res_m"],
            "grid_res_m": sc_info.get("grid_res_m", 5.0),
            "source_az": pair_info["source"]["sun_azimuth"],
            "source_el": pair_info["source"]["sun_elevation"],
            "ref_az": pair_info["reference"]["sun_azimuth"],
            "ref_el": pair_info["reference"]["sun_elevation"],
            "orig_s_shape": orig_s_shape,
            "orig_r_shape": orig_r_shape,
            "ground_truth": pair_info["ground_truth"].get(scale, None),
        }

        return s_arr, r_arr, meta_out

    @staticmethod
    def evaluate_ground_truth(
        M_affine: np.ndarray,
        gt_info: Optional[Dict[str, Any]],
        eval_coord_size: Tuple[int, int] = (400, 400),
        model_coord_size: Tuple[int, int] = (512, 512),
        res_m: float = 5.0,
    ) -> Optional[Dict[str, Any]]:
        """
        Evaluates estimated transformation matrix against ground-truth control points.
        The GT control points are annotated on a 400x400 coordinate grid.
        Properly rescales M_affine from model coordinates to GT coordinates.
        """
        if gt_info is None or "control_points" not in gt_info or len(gt_info["control_points"]) == 0:
            return None

        cps = gt_info["control_points"]
        gt_src = np.array([[c["src_x"], c["src_y"]] for c in cps], dtype=np.float32)
        gt_ref = np.array([[c["ref_x"], c["ref_y"]] for c in cps], dtype=np.float32)

        # Rescale M_affine to 400x400 coordinate system if needed
        # model points were on (512, 512), GT points are on (400, 400)
        sx = eval_coord_size[0] / float(model_coord_size[0])
        sy = eval_coord_size[1] / float(model_coord_size[1])

        # If M was estimated on 512: p_ref_512 = M_512 @ p_src_512
        # p_src_512 = p_src_400 / sx, p_ref_400 = p_ref_512 * sx
        # => p_ref_400 = S @ M_512 @ S^-1 @ p_src_400
        S = np.diag([sx, sy, 1.0])
        S_inv = np.diag([1.0 / sx, 1.0 / sy, 1.0])
        M_3x3 = np.vstack([M_affine, [0.0, 0.0, 1.0]])
        M_400 = (S @ M_3x3 @ S_inv)[:2, :]

        # Predict reference coordinates for each GT source point
        homo_src = np.hstack([gt_src, np.ones((len(gt_src), 1), dtype=np.float32)])
        pred_ref = (M_400 @ homo_src.T).T

        residuals_px = np.linalg.norm(pred_ref - gt_ref, axis=1)
        residuals_m = residuals_px * res_m

        mean_px = float(np.mean(residuals_px))
        rmse_px = float(np.sqrt(np.mean(residuals_px**2)))
        median_px = float(np.median(residuals_px))
        p90_px = float(np.percentile(residuals_px, 90))
        max_px = float(np.max(residuals_px))

        mean_m = mean_px * res_m
        rmse_m = rmse_px * res_m
        median_m = median_px * res_m
        ce90_m = p90_px * res_m

        subpixel_count = int(np.sum(residuals_px <= 1.5))
        subpixel_pct = float(subpixel_count / len(residuals_px)) * 100.0

        return {
            "num_gt_points": len(cps),
            "rmse_gt_px": rmse_px,
            "rmse_gt_m": rmse_m,
            "mean_gt_px": mean_px,
            "mean_gt_m": mean_m,
            "median_gt_px": median_px,
            "median_gt_m": median_m,
            "ce90_gt_m": ce90_m,
            "p90_gt_px": p90_px,
            "max_gt_px": max_px,
            "subpixel_accuracy_pct": subpixel_pct,
            "subpixel_points_count": subpixel_count,
            "gt_src_pts": gt_src.tolist(),
            "gt_ref_pts": gt_ref.tolist(),
            "pred_ref_pts": pred_ref.tolist(),
            "residuals_px": residuals_px.tolist(),
        }
