"""
Unit and Integration Tests for Radiometric Robustness, Anti-Hallucination,
and Coordinate-Aware Footprint Conditioning in Panjika.
"""

import math
import numpy as np
import torch

import sys
from pathlib import Path

_panjika_root = Path(__file__).resolve().parent.parent
if str(_panjika_root) not in sys.path:
    sys.path.insert(0, str(_panjika_root))

from core.multi_modal_adapter import check_radiometric_degeneracy
from core.pushbroom_geometry import PushbroomGeometryModel
from models.ephemeris_embedding import FourierEphemerisEmbedding, LunarGeoSolarEmbedding
from models.panjika import Panjika
from models.panjika_xfactor import PanjikaX
from data.processed_dataset import ProcessedLunarDataset, resolve_dataset_dir, STATUS_VALID_GT


def test_pitch_black_degeneracy_detection():
    # Pitch black array (e.g. permanently shadowed region interior)
    black_img = np.zeros((256, 256), dtype=np.float32)
    degen = check_radiometric_degeneracy(black_img)
    assert degen["is_degenerate"] is True
    assert degen["black_fraction"] >= 0.90
    assert "Pitch black" in degen["reason"] or "Near-zero variance" in degen["reason"]


def test_saturated_white_degeneracy_detection():
    # Saturated white array (e.g. overexposed specular flash / blank artifact)
    white_img = np.ones((256, 256), dtype=np.float32)
    degen = check_radiometric_degeneracy(white_img)
    assert degen["is_degenerate"] is True
    assert degen["white_fraction"] >= 0.90
    assert "Saturated white" in degen["reason"] or "Near-zero variance" in degen["reason"]


def test_panjika_rejects_pitch_black_without_hallucinating():
    model = Panjika(d_model=64, n_heads=2, num_layers=1)
    model.eval()

    # Create one valid textured synthetic image and one pitch black image
    np.random.seed(42)
    valid_np = np.random.uniform(0.2, 0.8, (256, 256)).astype(np.float32)
    valid_tensor = torch.from_numpy(valid_np).unsqueeze(0).repeat(3, 1, 1).unsqueeze(0)

    black_tensor = torch.zeros((1, 3, 256, 256), dtype=torch.float32)

    with torch.no_grad():
        out = model(black_tensor, valid_tensor)

    assert out["status"] == "rejected_degenerate_radiometry"
    assert len(out["pts_A"]) == 0
    assert len(out["pts_B"]) == 0
    assert len(out["confidence"]) == 0


def test_panjika_rejects_saturated_white_without_hallucinating():
    model = Panjika(d_model=64, n_heads=2, num_layers=1)
    model.eval()

    white_tensor = torch.ones((1, 3, 256, 256), dtype=torch.float32)
    valid_tensor = torch.rand((1, 3, 256, 256), dtype=torch.float32)

    with torch.no_grad():
        out = model(valid_tensor, white_tensor)

    assert out["status"] == "rejected_degenerate_radiometry"
    assert len(out["pts_A"]) == 0
    assert len(out["pts_B"]) == 0


def test_panjika_xfactor_rejects_degenerate_inputs():
    model = PanjikaX(d_model=64, n_heads=2, num_layers=1)
    model.eval()

    black_tensor = torch.zeros((1, 3, 256, 256), dtype=torch.float32)
    valid_tensor = torch.rand((1, 3, 256, 256), dtype=torch.float32)

    with torch.no_grad():
        out = model(black_tensor, valid_tensor)

    assert out["status"] == "rejected_degenerate_radiometry"
    assert len(out["pts_A"]) == 0


def test_coordinate_prior_gating():
    model = Panjika(d_model=64, n_heads=2, num_layers=1)
    model.eval()

    # Create textured synthetic image
    x = torch.linspace(-5, 5, 256)
    y = torch.linspace(-5, 5, 256)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    crater_pattern = (torch.sin(xx) * torch.cos(yy) * 0.4 + 0.5).unsqueeze(0).repeat(3, 1, 1).unsqueeze(0)

    # Tight coordinate prior around offset (0, 0) with small radius 16px
    prior_tight = {"dx_px": 0.0, "dy_px": 0.0, "radius_px": 16.0}

    with torch.no_grad():
        _, _, _, _, match_prob = model.forward_features(
            crater_pattern, crater_pattern, coord_prior=prior_tight
        )

    # Elements far away from diagonal should be zeroed out
    H_c, W_c = 256 // 8, 256 // 8
    # Point (0, 0) vs Point (31, 31) distance is ~43 cells (344px), way beyond 16px
    idx_far_A = 0
    idx_far_B = H_c * W_c - 1
    assert match_prob[0, idx_far_A, idx_far_B].item() == 0.0


def test_footprint_disjoint_detection():
    # Footprint A at South Pole Shackleton (-89.9 lat)
    corners_A = {
        "upper_left": (-89.8, 0.0),
        "upper_right": (-89.8, 5.0),
        "lower_right": (-89.9, 5.0),
        "lower_left": (-89.9, 0.0),
    }

    # Footprint B at Equatorial Mare Tranquillitatis (+8.5 lat)
    corners_B = {
        "upper_left": (8.5, 30.0),
        "upper_right": (8.5, 31.0),
        "lower_right": (8.4, 31.0),
        "lower_left": (8.4, 30.0),
    }

    overlap = PushbroomGeometryModel.compute_footprint_overlap(corners_A, corners_B)
    assert overlap["has_coordinates"] is True
    assert overlap["is_overlapping"] is False
    assert overlap["overlap_ratio"] == 0.0


def test_lunar_geo_solar_embedding():
    embedder = LunarGeoSolarEmbedding(in_dim=9, num_frequencies=4, d_model=64)
    solar_vec = torch.tensor([0.707, 0.707, 0.5, 0.866], dtype=torch.float32)
    geo_coords = (-89.5, 120.0)
    scale_ratio = 4.0

    emb = embedder(solar_vec=solar_vec, geo_coords_deg=geo_coords, scale_ratio=scale_ratio)
    assert emb.shape == (1, 64)
    assert not torch.isnan(emb).any()


def test_processed_dataset_loader():
    ds_dir = resolve_dataset_dir()
    if not ds_dir.exists():
        print("[SKIP] Optional 'processed' dataset directory not found locally.")
        return
    ds = ProcessedLunarDataset(mode="annotated")
    assert len(ds) >= 90
    item = ds[0]
    assert item["is_valid_gt"] is True
    assert item["tensor_A"].shape == (3, 512, 512)
    assert item["tensor_B"].shape == (3, 512, 512)
    assert len(item["pts_A"]) >= 3
    assert len(item["pts_B"]) >= 3
    assert item["geo_coords"].shape == (2,)


if __name__ == "__main__":
    test_pitch_black_degeneracy_detection()
    test_saturated_white_degeneracy_detection()
    test_panjika_rejects_pitch_black_without_hallucinating()
    test_panjika_rejects_saturated_white_without_hallucinating()
    test_panjika_xfactor_rejects_degenerate_inputs()
    test_coordinate_prior_gating()
    test_footprint_disjoint_detection()
    test_lunar_geo_solar_embedding()
    test_processed_dataset_loader()
    print("ALL RADIOMETRIC, ANTI-HALLUCINATION & COORDINATE TESTS PASSED!")
