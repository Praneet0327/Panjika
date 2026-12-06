"""
Comprehensive Evaluation Metrics for ISRO Problem Statement 26166.
Evaluates RMSE, inlier ratio, sub-pixel accuracy, and spatial uniformity.
"""

import math
import numpy as np
from typing import Dict, Any, List, Optional
try:
    from core.anms import compute_spatial_uniformity
except ImportError:
    from ..core.anms import compute_spatial_uniformity


class RegistrationEvaluator:
    """
    Computes all standard ISRO performance metrics for lunar image correspondence:
      1. RMSE (source pixels and ground meters)
      2. Median Error
      3. Inlier Count & Inlier Ratio
      4. Sub-pixel match percentages (< 1.0 px and < 0.5 px)
      5. Spatial Uniformity Index
    """

    @staticmethod
    def evaluate(
        residuals_px: np.ndarray,
        src_gsd: float,
        total_candidates: int,
        inlier_mask: np.ndarray,
        inlier_pts: np.ndarray,
        image_bounds: tuple,
    ) -> Dict[str, Any]:
        inliers_count = int(np.sum(inlier_mask))
        inlier_ratio = float(inliers_count / total_candidates) if total_candidates > 0 else 0.0

        if len(residuals_px) == 0:
            return {
                "inlier_count": 0,
                "inlier_ratio": 0.0,
                "rmse_px": float("inf"),
                "median_px": float("inf"),
                "rmse_m": float("inf"),
                "median_m": float("inf"),
                "subpixel_pct": 0.0,
                "halfpixel_pct": 0.0,
                "spatial_uniformity": {"uniformity_index": 0.0},
            }

        rmse_px = float(np.sqrt(np.mean(residuals_px ** 2)))
        median_px = float(np.median(residuals_px))
        p90_px = float(np.percentile(residuals_px, 90))

        rmse_m = rmse_px * src_gsd
        median_m = median_px * src_gsd
        p90_m = p90_px * src_gsd

        subpixel_pct = float(np.mean(residuals_px < 1.0) * 100.0)
        halfpixel_pct = float(np.mean(residuals_px < 0.5) * 100.0)

        # Uniformity evaluation
        uniformity = compute_spatial_uniformity(inlier_pts, image_bounds)

        return {
            "total_candidates": total_candidates,
            "inlier_count": inliers_count,
            "inlier_ratio": inlier_ratio,
            "rmse_px": rmse_px,
            "median_px": median_px,
            "p90_px": p90_px,
            "rmse_meters": rmse_m,
            "median_meters": median_m,
            "p90_meters": p90_m,
            "subpixel_accuracy_pct": subpixel_pct,
            "halfpixel_accuracy_pct": halfpixel_pct,
            "spatial_uniformity": uniformity,
        }
