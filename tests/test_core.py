"""
Unit tests for Panjika Core modules: PDS Parser, Illumination, Adapters, Geometry, and ANMS.
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import torch
import cv2

_panjika_root = Path(__file__).resolve().parent.parent
if str(_panjika_root) not in sys.path:
    sys.path.insert(0, str(_panjika_root))

from core.pds_parser import PDSMetadataParser
from core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor, apply_clahe
from core.multi_modal_adapter import IIRSAdapter, PanchromaticAdapter, SensorModalityNormalizer
from core.pushbroom_geometry import PushbroomGeometryModel, CoarseDisplacementEstimator
from core.scale_pyramid import ScalePyramidResampler
from core.anms import adaptive_non_maximal_suppression, compute_spatial_uniformity


class TestPanjikaCore(unittest.TestCase):

    def test_lommel_seeliger(self):
        norm = LommelSeeligerNormalizer()
        dummy_img = np.ones((100, 100), dtype=np.float32)
        out = norm(dummy_img, incidence_deg=60.0, emission_deg=0.0)
        self.assertEqual(out.shape, (100, 100))
        self.assertTrue(np.all(out > 0))

    def test_phase_congruency(self):
        extractor = PhaseCongruencyExtractor(n_scales=2, n_orientations=3)
        dummy_img = np.random.rand(128, 128).astype(np.float32)
        pc = extractor.compute(dummy_img)
        self.assertEqual(pc.shape, (128, 128))
        self.assertTrue(np.all(pc >= 0.0) and np.all(pc <= 1.0))

    def test_iirs_adapter(self):
        adapter = IIRSAdapter(in_channels=256, bottleneck_channels=16)
        cube = torch.rand(1, 256, 32, 32)
        pseudo_pan, spectral = adapter(cube)
        self.assertEqual(pseudo_pan.shape, (1, 1, 32, 32))
        self.assertEqual(spectral.shape, (1, 16, 32, 32))

    def test_panchromatic_adapter(self):
        adapter = PanchromaticAdapter()
        striped_img = np.ones((100, 100), dtype=np.float32) * 100
        striped_img[:, ::2] += 20.0  # simulated striping
        destriped = adapter.destripe_pushbroom(striped_img)
        self.assertLess(np.std(np.median(destriped, axis=0)), np.std(np.median(striped_img, axis=0)))

    def test_anms_uniformity(self):
        np.random.seed(42)
        # Cluster of 500 points near (100, 100) and sparse points elsewhere
        clustered = np.random.normal(loc=100, scale=10, size=(400, 2))
        scattered = np.random.uniform(low=0, high=500, size=(100, 2))
        pts = np.vstack([clustered, scattered])
        scores = np.random.rand(len(pts))

        selected_idx = adaptive_non_maximal_suppression(pts, scores, num_points=50)
        self.assertEqual(len(selected_idx), 50)
        selected_pts = pts[selected_idx]

        uniformity = compute_spatial_uniformity(selected_pts, (500, 500))
        self.assertGreater(uniformity["occupancy_ratio"], 0.1)

    def test_scale_pyramid(self):
        resampler = ScalePyramidResampler()
        img = np.ones((200, 200), dtype=np.float32)
        resampled, scale = resampler.resample_to_target_gsd(img, current_gsd=0.25, target_gsd=0.5)
        self.assertEqual(resampled.shape, (100, 100))
        self.assertAlmostEqual(scale, 0.5)


if __name__ == "__main__":
    unittest.main()
