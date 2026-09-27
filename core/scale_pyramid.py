"""
Scale-Invariant Pyramid Resampler and Ground-Resolution Matcher.
Enables seamless correspondence across multi-scale missions (OHRC 0.25m, TMC-2 5m, IIRS 80m, LRO NAC 0.5m, SELENE 10m).
"""

import math
import numpy as np
import cv2
from typing import Tuple, Dict, Any, Optional, List


class ScalePyramidResampler:
    """
    Manages multi-resolution scale pyramids and resamples images to common ground sampling distances (GSD).
    """

    @staticmethod
    def resample_to_target_gsd(
        img: np.ndarray,
        current_gsd: float,
        target_gsd: float,
        interpolation: int = cv2.INTER_LINEAR,
    ) -> Tuple[np.ndarray, float]:
        """
        Resamples img from current_gsd (m/px) to target_gsd (m/px).
        Returns:
            (resampled_image, scale_factor)
        """
        if abs(current_gsd - target_gsd) < 1e-4:
            return img.copy(), 1.0

        scale = current_gsd / target_gsd
        h, w = img.shape[:2]
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        # If downsampling significantly, apply Gaussian blur to avoid aliasing
        if scale < 0.5:
            sigma = 0.5 * (1.0 / scale)
            blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
            resampled = cv2.resize(blurred, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            resampled = cv2.resize(img, (new_w, new_h), interpolation=interpolation)

        return resampled, scale

    @staticmethod
    def build_pyramid(img: np.ndarray, base_gsd: float, levels: int = 3) -> List[Dict[str, Any]]:
        """
        Builds a multi-scale pyramid:
        Level 0: base_gsd
        Level 1: 2 * base_gsd
        Level 2: 4 * base_gsd
        """
        pyramid = []
        curr_img = img
        curr_gsd = base_gsd

        for lvl in range(levels):
            pyramid.append({
                "level": lvl,
                "image": curr_img,
                "gsd": curr_gsd,
                "shape": curr_img.shape,
            })
            if lvl < levels - 1:
                h, w = curr_img.shape[:2]
                curr_img = cv2.pyrDown(curr_img)
                curr_gsd = curr_gsd * 2.0

        return pyramid

    @staticmethod
    def extract_ground_patch(
        img: np.ndarray,
        center_m: Tuple[float, float],
        patch_size_m: float,
        gsd: float,
        origin_m: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Extracts a ground-aligned patch of patch_size_m x patch_size_m.
        Args:
            center_m: (cx_meters, cy_meters) relative to origin_m
            patch_size_m: width and height in meters on the lunar surface
            gsd: pixel resolution in meters/pixel
        Returns:
            patch: (H_px, W_px)
            bbox_px: (ymin, ymax, xmin, xmax)
        """
        cx_px = int(round((center_m[0] - origin_m[0]) / gsd))
        cy_px = int(round((center_m[1] - origin_m[1]) / gsd))
        half_size_px = int(round((patch_size_m / 2.0) / gsd))

        h, w = img.shape[:2]
        xmin = max(0, cx_px - half_size_px)
        xmax = min(w, cx_px + half_size_px)
        ymin = max(0, cy_px - half_size_px)
        ymax = min(h, cy_px + half_size_px)

        patch = img[ymin:ymax, xmin:xmax]
        return patch, (ymin, ymax, xmin, xmax)

    @staticmethod
    def get_common_matching_gsd(src_gsd: float, ref_gsd: float) -> float:
        """
        Determines the optimal shared GSD for matching two multi-scale images:
        Pins to max(src_gsd, ref_gsd) with a conservative lower bound to ensure
        both sensors provide informative features without extreme interpolation.
        """
        # If difference is within 2x, choose the coarser resolution to avoid hallucinating details
        coarser = max(src_gsd, ref_gsd)
        finer = min(src_gsd, ref_gsd)

        # For OHRC (0.25m) vs LRO NAC (0.5m), 0.5m or 1.0m is ideal
        if coarser <= 1.0:
            return 1.0
        # For TMC-2 (5m) vs LRO NAC (0.5m), 5.0m is ideal
        elif coarser <= 5.0:
            return 5.0
        # For IIRS (80m) vs TMC-2 (5m) or SELENE (10m), 20.0m - 40.0m is optimal
        elif coarser <= 20.0:
            return 10.0
        else:
            return 40.0
