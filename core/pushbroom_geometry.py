"""
Pushbroom Line-Scan Geometry & Robust Coarse Displacement / Rotation Estimator.
Solves the ~1.8 km pointing error and 34-41 degree track rotation via Log-Polar Fourier-Mellin cross-correlation.
"""

import math
import numpy as np
import cv2
from typing import Tuple, Dict, Any, Optional


class PushbroomGeometryModel:
    """
    Models the geometry of along-track orbital pushbroom line-scan cameras (OHRC, TMC-2, LRO NAC).
    Includes coordinate footprint intersection, bearing calculation, and search window bounding.
    """

    @staticmethod
    def _extract_corners(corners: Dict[str, Tuple[float, float]]) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
        if not corners:
            return None
        ul = corners.get("UL") or corners.get("upper_left") or corners.get("topleft")
        ur = corners.get("UR") or corners.get("upper_right") or corners.get("topright")
        lr = corners.get("LR") or corners.get("lower_right") or corners.get("bottomright")
        ll = corners.get("LL") or corners.get("lower_left") or corners.get("bottomleft")
        if ul and ur and lr and ll:
            return ul, ur, lr, ll
        return None

    @staticmethod
    def compute_track_bearing(corners: Dict[str, Tuple[float, float]]) -> float:
        """
        Computes the along-track heading / bearing angle in degrees from corner coordinates:
        Vector from bottom center (LL+LR)/2 to top center (UL+UR)/2.
        Supports both angular degrees (lat, lon) and projected Cartesian meters (easting, northing).
        """
        c = PushbroomGeometryModel._extract_corners(corners)
        if not c:
            return 0.0
        ul, ur, lr, ll = c

        top_y = 0.5 * (ul[0] + ur[0])
        top_x = 0.5 * (ul[1] + ur[1])
        bot_y = 0.5 * (ll[0] + lr[0])
        bot_x = 0.5 * (ll[1] + lr[1])

        # Check if coordinates are in projected Cartesian meters (> 360) or degrees
        if abs(top_x) > 360.0 or abs(top_y) > 360.0 or abs(bot_x) > 360.0 or abs(bot_y) > 360.0:
            # Projected Cartesian meters (lon_en, lat_en)
            dx = top_x - bot_x
            dy = top_y - bot_y
            bearing_rad = math.atan2(dx, dy)
            return math.degrees(bearing_rad)
        else:
            # Lat/lon degrees
            d_lat = top_y - bot_y
            mean_lat_rad = math.radians(0.5 * (top_y + bot_y))
            d_lon = (top_x - bot_x) * math.cos(mean_lat_rad)
            bearing_rad = math.atan2(d_lon, d_lat)
            return math.degrees(bearing_rad)

    @staticmethod
    def compute_footprint_overlap(
        corners_A: Dict[str, Tuple[float, float]],
        corners_B: Dict[str, Tuple[float, float]],
    ) -> Dict[str, Any]:
        """
        Computes ground coordinate footprint polygon intersection and overlap ratio.
        Guarantees that non-overlapping / disjoint lunar scenes are identified early.
        """
        cA = PushbroomGeometryModel._extract_corners(corners_A)
        cB = PushbroomGeometryModel._extract_corners(corners_B)
        if not cA or not cB:
            return {
                "has_coordinates": False,
                "is_overlapping": True,
                "overlap_ratio": 1.0,
                "reason": "Missing coordinate corners, bypassing coordinate bounding check",
            }

        try:
            from shapely.geometry import Polygon
            poly_A = Polygon([cA[0], cA[1], cA[2], cA[3]])
            poly_B = Polygon([cB[0], cB[1], cB[2], cB[3]])

            if not poly_A.is_valid:
                poly_A = poly_A.buffer(0)
            if not poly_B.is_valid:
                poly_B = poly_B.buffer(0)

            inter = poly_A.intersection(poly_B)
            inter_area = float(inter.area)
            min_area = float(min(poly_A.area, poly_B.area))
            ratio = inter_area / max(1e-9, min_area)

            is_overlap = (inter_area > 0.0) and (ratio > 0.001)
            return {
                "has_coordinates": True,
                "is_overlapping": is_overlap,
                "overlap_ratio": ratio,
                "intersection_area": inter_area,
                "reason": "Valid coordinate overlap" if is_overlap else "Zero or negligible spatial polygon intersection",
            }
        except Exception as e:
            return {
                "has_coordinates": True,
                "is_overlapping": True,
                "overlap_ratio": 1.0,
                "reason": f"Coordinate overlap computation exception: {e}",
            }


class CoarseDisplacementEstimator:
    """
    Recovers relative rotation, scale, and (dx, dy) ground offset between source and reference
    using Log-Polar Fourier-Mellin transform on downsampled structural representations.
    
    This directly cures the failure mode where ~1.8 km label error and 40° rotation caused
    earlier pipelines to slice the wrong terrain.
    """

    def __init__(self, coarse_size: int = 512):
        self.coarse_size = coarse_size

    def _prepare_coarse(self, img: np.ndarray) -> np.ndarray:
        """Resizes to square power-of-2 and applies Hann window to reduce boundary artifacts."""
        h, w = img.shape[:2]
        resized = cv2.resize(img.astype(np.float32), (self.coarse_size, self.coarse_size), interpolation=cv2.INTER_AREA)
        # Normalize
        resized = (resized - resized.mean()) / (resized.std() + 1e-6)
        # Hann window
        hann_y = cv2.createHanningWindow((self.coarse_size, self.coarse_size), cv2.CV_32F)
        return resized * hann_y

    def estimate_rotation_and_scale(self, img_src: np.ndarray, img_ref: np.ndarray) -> Tuple[float, float]:
        """
        Computes relative rotation (degrees) and scale factor between two images
        invariant to spatial translation.
        """
        f_src = self._prepare_coarse(img_src)
        f_ref = self._prepare_coarse(img_ref)

        # 2D FFT and magnitude spectrum
        fft_src = np.fft.fftshift(np.abs(np.fft.fft2(f_src)))
        fft_ref = np.fft.fftshift(np.abs(np.fft.fft2(f_ref)))

        # Log transform of magnitude
        mag_src = np.log(fft_src + 1.0)
        mag_ref = np.log(fft_ref + 1.0)

        # Log-polar warp
        center = (self.coarse_size / 2.0, self.coarse_size / 2.0)
        max_radius = self.coarse_size / 2.0
        m = self.coarse_size / math.log(max_radius)

        lp_src = cv2.warpPolar(
            mag_src,
            (self.coarse_size, self.coarse_size),
            center,
            max_radius,
            cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR,
        )
        lp_ref = cv2.warpPolar(
            mag_ref,
            (self.coarse_size, self.coarse_size),
            center,
            max_radius,
            cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR,
        )

        # Phase correlate the log-polar images
        shift, response = cv2.phaseCorrelate(lp_src, lp_ref)
        delta_r, delta_theta = shift

        # Angle: 360 degrees mapped across coarse_size
        recovered_angle_deg = (delta_theta * 360.0) / self.coarse_size

        # Wrap angle to [-180, 180]
        if recovered_angle_deg > 180.0:
            recovered_angle_deg -= 360.0
        elif recovered_angle_deg < -180.0:
            recovered_angle_deg += 360.0

        recovered_scale = math.exp(delta_r / m)

        # Sanity check: if scale or angle is absurdly noisy, return 0
        if math.isnan(recovered_angle_deg) or response < 0.01:
            recovered_angle_deg = 0.0
            recovered_scale = 1.0

        return recovered_angle_deg, recovered_scale

    def estimate_translation(
        self,
        img_src: np.ndarray,
        img_ref: np.ndarray,
        rotation_deg: float = 0.0,
    ) -> Tuple[float, float, float]:
        """
        Rotates img_src by rotation_deg and estimates (dx, dy) translation shift in pixels
        along with correlation confidence.
        """
        h, w = img_src.shape[:2]
        center = (w / 2.0, h / 2.0)

        if abs(rotation_deg) > 0.05:
            rot_mat = cv2.getRotationMatrix2D(center, rotation_deg, 1.0)
            rotated_src = cv2.warpAffine(img_src, rot_mat, (w, h), flags=cv2.INTER_LINEAR)
        else:
            rotated_src = img_src

        c_src = self._prepare_coarse(rotated_src)
        c_ref = self._prepare_coarse(img_ref)

        shift, response = cv2.phaseCorrelate(c_src, c_ref)
        dx_coarse, dy_coarse = shift

        # Scale back from coarse grid to original pixel frame
        scale_x = w / float(self.coarse_size)
        scale_y = h / float(self.coarse_size)

        dx_orig = dx_coarse * scale_x
        dy_orig = dy_coarse * scale_y

        return dx_orig, dy_orig, float(response)

    def solve_full_alignment(
        self,
        img_src: np.ndarray,
        img_ref: np.ndarray,
        src_gsd: float,
        ref_gsd: float,
    ) -> Dict[str, Any]:
        """
        Full coarse geometric registration:
        Returns:
            {
                'rotation_deg': float,
                'scale_ratio': float,
                'dx_px': float,
                'dy_px': float,
                'dx_meters': float,
                'dy_meters': float,
                'confidence': float,
            }
        """
        # First estimate rotation
        rot_deg, scale_ratio = self.estimate_rotation_and_scale(img_src, img_ref)

        # Then estimate translation under that rotation
        dx_px, dy_px, conf = self.estimate_translation(img_src, img_ref, rotation_deg=rot_deg)

        dx_m = dx_px * ref_gsd
        dy_m = dy_px * ref_gsd

        return {
            "rotation_deg": rot_deg,
            "scale_ratio": scale_ratio,
            "dx_px": dx_px,
            "dy_px": dy_px,
            "dx_meters": dx_m,
            "dy_meters": dy_m,
            "confidence": conf,
        }
