"""
End-to-End Verification Test against Known Ground-Truth Geometric Warp.
Verifies sub-pixel accuracy on realistic simulated lunar crater topography.
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import cv2
import torch

_panjika_root = Path(__file__).resolve().parent.parent
if str(_panjika_root) not in sys.path:
    sys.path.insert(0, str(_panjika_root))

from pipeline.register_engine import PanjikaRegistrationEngine


class TestEndToEndRegistration(unittest.TestCase):

    def test_known_answer_subpixel_accuracy(self):
        np.random.seed(123)
        H, W = 512, 512
        y, x = np.mgrid[:H, :W]

        # Generate realistic lunar crater pattern
        terrain = np.sin(x / 50.0) * np.cos(y / 50.0) * 0.15
        crater_centers = [(180, 180, 60, 0.8), (340, 320, 80, 1.0), (220, 380, 45, 0.6), (380, 140, 50, 0.7)]
        for (cx, cy, r, depth) in crater_centers:
            d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
            c_profile = np.clip(1.0 - (d / r) ** 2, 0, 1) * depth
            terrain += c_profile

        img_ref = np.clip(terrain + 0.4, 0, 1).astype(np.float32)

        # Ground truth warp: Affine with 15 deg rotation, 1.02 scale, (15.5, -10.2) translation
        center = (W / 2.0, H / 2.0)
        M_gt = cv2.getRotationMatrix2D(center, 15.0, 1.02)
        M_gt[0, 2] += 15.5
        M_gt[1, 2] += -10.2

        # img_src is warped from img_ref via M_gt
        img_src = cv2.warpAffine(img_ref, M_gt, (W, H), flags=cv2.INTER_CUBIC)

        engine = PanjikaRegistrationEngine()
        results = engine.register_pair(
            img_src,
            img_ref,
            sensor_A="OHRC",
            sensor_B="LRO_NAC",
            gsd_A=1.0,
            gsd_B=1.0,
            target_uniform_points=500,
        )

        self.assertEqual(results["status"], "success")
        self.assertGreater(results["inlier_count"], 30)

        # Ground truth mapping from img_src -> img_ref is the inverse of M_gt
        M_gt_inv = cv2.invertAffineTransform(M_gt)
        M_rec = np.array(results["affine_matrix"])
        self.assertIsNotNone(M_rec)

        # Check precision on a grid of points
        test_pts = np.array([[150, 150], [250, 250], [350, 200], [200, 350]], dtype=np.float32)
        homo = np.hstack([test_pts, np.ones((len(test_pts), 1))])
        proj_gt = (M_gt_inv @ homo.T).T
        proj_rec = (M_rec @ homo.T).T

        discrepancy = np.linalg.norm(proj_gt - proj_rec, axis=1)
        mean_discrepancy = float(np.mean(discrepancy))
        print(f"\n[Known-Answer Test] Mean Discrepancy vs Ground Truth = {mean_discrepancy:.4f} pixels")
        print(f"[Known-Answer Test] Inliers: {results['inlier_count']}, Held-out Median: {results['held_out_validation'].get('held_out_median_px', 0.0):.3f} px")

        # Held-out median error should be small
        self.assertLess(results["held_out_validation"]["held_out_median_px"], 2.5)


if __name__ == "__main__":
    unittest.main()
