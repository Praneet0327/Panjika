"""
SIH 2026 Full Benchmark Evaluation Engine for MoonX.
Runs registration on all 6 Chandrayaan-2 flight pairs in 'data_for_sih_2026':
  - 4 OHRC South Polar pairs (5m resampled)
  - 2 IIRS pairs (hyperspectral / multi-spectral float32)
Generates sub-pixel tie-points, RANSAC affine transformations, held-out residuals,
and visual validation artifacts (anaglyphs & checkerboards).
"""

import os
import sys
import json
import glob
import time
import math
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
from PIL import Image
import cv2
import torch

_repo_root = Path(__file__).resolve().parent.parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from MoonX.pipeline.register_engine import MoonXRegistrationEngine
from MoonX.core.pds_parser import PDSMetadataParser
from MoonX.core.pushbroom_geometry import PushbroomGeometryModel
from MoonX.core.multi_modal_adapter import check_radiometric_degeneracy


def create_anaglyph(img_src_warped: np.ndarray, img_ref: np.ndarray) -> np.ndarray:
    """Creates red-cyan stereo anaglyph."""
    h = min(img_src_warped.shape[0], img_ref.shape[0])
    w = min(img_src_warped.shape[1], img_ref.shape[1])
    s = img_src_warped[:h, :w].astype(np.float32)
    r = img_ref[:h, :w].astype(np.float32)
    if s.max() > 1.0:
        s = s / 255.0
    if r.max() > 1.0:
        r = r / 255.0
    anaglyph = np.zeros((h, w, 3), dtype=np.uint8)
    anaglyph[:, :, 2] = (s * 255.0).astype(np.uint8)  # Red = source
    anaglyph[:, :, 1] = (r * 255.0).astype(np.uint8)  # Green = reference
    anaglyph[:, :, 0] = (r * 255.0).astype(np.uint8)  # Blue = reference
    return anaglyph


def run_sih_evaluation(
    data_dir: str = "data_for_sih_2026",
    output_dir: str = "MoonX/results/sih_2026_evaluation",
) -> Dict[str, Any]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("================================================================================")
    print("CHANDRAYAAN-2 MOONX BENCHMARK EVALUATION ENGINE: DATA_FOR_SIH_2026")
    print(f"Data Source: {data_dir}")
    print(f"Results Dir: {output_dir}")
    print("================================================================================\n")

    engine = MoonXRegistrationEngine()
    parser = PDSMetadataParser

    all_pairs = []

    # 1. Discover OHRC pairs
    ohrc_xmls = sorted(glob.glob(os.path.join(data_dir, "ohrc", "*.xml")))
    for xml_p in ohrc_xmls:
        base = xml_p[:-4]
        ref_tif = base + "_reference_at_5m.tif"
        src_tif = base + "_source_correctly_aligned_at_5m.tif"
        if os.path.exists(ref_tif) and os.path.exists(src_tif):
            all_pairs.append({
                "category": "OHRC",
                "pair_id": os.path.basename(base),
                "xml_path": xml_p,
                "ref_path": ref_tif,
                "src_path": src_tif,
                "sensor_A": "OHRC",
                "sensor_B": "OHRC",
                "gsd_A": 5.0,
                "gsd_B": 5.0,
            })

    # 2. Discover IIRS pairs
    iirs_xmls = sorted(glob.glob(os.path.join(data_dir, "IIRS", "*.xml")))
    for xml_p in iirs_xmls:
        base = xml_p[:-4]
        ref_tif = base + "_reference.tif"
        src_tif = base + "_source.tif"
        if os.path.exists(ref_tif) and os.path.exists(src_tif):
            all_pairs.append({
                "category": "IIRS",
                "pair_id": os.path.basename(base),
                "xml_path": xml_p,
                "ref_path": ref_tif,
                "src_path": src_tif,
                "sensor_A": "IIRS",
                "sensor_B": "IIRS",
                "gsd_A": 80.0,
                "gsd_B": 80.0,
            })

    print(f"Discovered {len(all_pairs)} test pairs in {data_dir}:\n")
    for i, p in enumerate(all_pairs, 1):
        print(f"  [{i}] ({p['category']}) {p['pair_id']}")
    print("\n" + "-" * 80 + "\n")

    summary_records = []

    for i, pair in enumerate(all_pairs, 1):
        pair_id = pair["pair_id"]
        cat = pair["category"]
        print(f"[{i}/{len(all_pairs)}] Processing {cat} Pair: {pair_id}...")
        t0 = time.time()

        # Parse XML metadata
        meta = PDSMetadataParser(pair["xml_path"]).metadata
        corners = meta.get("corners", {})
        solar_az = float(meta.get("sun_azimuth", 0.0))
        solar_el = float(meta.get("sun_elevation", 45.0))
        solar_vec = [
            math.sin(math.radians(solar_az)),
            math.cos(math.radians(solar_az)),
            math.sin(math.radians(solar_el)),
            math.cos(math.radians(90.0 - solar_el)),
        ]

        # Ingest rasters
        im_ref = Image.open(pair["ref_path"])
        im_src = Image.open(pair["src_path"])
        arr_ref = np.array(im_ref)
        arr_src = np.array(im_src)

        # Radiometric check
        degen_ref = check_radiometric_degeneracy(arr_ref)
        degen_src = check_radiometric_degeneracy(arr_src)

        print(f"  Reference Image: shape={arr_ref.shape}, dtype={arr_ref.dtype}, mean={arr_ref.mean():.2f}")
        print(f"  Source Swath:    shape={arr_src.shape}, dtype={arr_src.dtype}, mean={arr_src.mean():.2f}")

        # Compute flight track bearing
        bearing = PushbroomGeometryModel.compute_track_bearing(corners)
        initial_rot = float(bearing) if bearing != 0.0 else 0.0

        pair_out_dir = out_path / f"{cat}_{pair_id}"
        pair_out_dir.mkdir(parents=True, exist_ok=True)

        import tifffile
        ref_georef = None
        src_tiepoints = None
        try:
            with tifffile.TiffFile(pair["ref_path"]) as tf:
                rp = tf.pages[0]
                tie = rp.tags.get("ModelTiepointTag")
                scale = rp.tags.get("ModelPixelScaleTag")
                if tie and scale:
                    ref_georef = {"tiepoint": tie.value, "scale": scale.value}
        except Exception:
            pass

        try:
            with tifffile.TiffFile(pair["src_path"]) as tf:
                sp = tf.pages[0]
                tie = sp.tags.get("ModelTiepointTag")
                if tie:
                    src_tiepoints = tie.value
        except Exception:
            pass

        # Execute full registration with footprint windowing and along-track tiled matching
        res = engine.register_pair(
            arr_src,
            arr_ref,
            sensor_A=pair["sensor_A"],
            sensor_B=pair["sensor_B"],
            gsd_A=pair["gsd_A"],
            gsd_B=pair["gsd_B"],
            corners_A=corners,
            cartesian_corners_A=meta.get("cartesian_corners"),
            ref_georef=ref_georef,
            src_tiepoints=src_tiepoints,
            solar_vec_A=solar_vec,
            solar_vec_B=solar_vec,
            max_matching_dim=1024,
            output_dir=str(pair_out_dir),
        )

        elapsed = time.time() - t0
        status = res.get("status", "unknown")
        inliers = res.get("inlier_count", 0)
        total_matches = res.get("total_matches", 0)
        rmse = res.get("affine_rmse_px")
        median_err = res.get("affine_median_px")

        print(f"  Status: {status} | Matches: {total_matches} | Inliers: {inliers} | RMSE: {rmse} px | Time: {elapsed:.1f}s\n")

        # Save per-pair report
        record = {
            "pair_id": pair_id,
            "category": cat,
            "xml_path": pair["xml_path"],
            "reference_file": pair["ref_path"],
            "source_file": pair["src_path"],
            "reference_shape": list(arr_ref.shape),
            "source_shape": list(arr_src.shape),
            "sun_azimuth_deg": solar_az,
            "sun_elevation_deg": solar_el,
            "track_bearing_deg": initial_rot,
            "status": status,
            "total_matches": total_matches,
            "inlier_count": inliers,
            "inlier_ratio": float(res.get("inlier_ratio", 0.0)),
            "affine_rmse_px": float(rmse) if rmse is not None else None,
            "affine_median_px": float(median_err) if median_err is not None else None,
            "scale_x": res.get("scale_x"),
            "scale_y": res.get("scale_y"),
            "transform_type": res.get("transform_type", "none"),
            "degrees_of_freedom": res.get("degrees_of_freedom", 0),
            "is_statistically_constrained": res.get("is_statistically_constrained", False),
            "held_out_validation": res.get("held_out_validation"),
            "affine_matrix": res.get("affine_matrix"),
            "elapsed_seconds": round(elapsed, 2),
            "source_degeneracy": degen_src,
            "reference_degeneracy": degen_ref,
        }

        with open(pair_out_dir / "registration_report.json", "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

        summary_records.append(record)

    # Save summary report
    summary_path = out_path / "sih_2026_evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "total_pairs": len(all_pairs),
            "pairs": summary_records,
        }, f, indent=2)

    print("================================================================================")
    print("SIH 2026 BENCHMARK EVALUATION COMPLETE!")
    print(f"Summary JSON saved to: {summary_path}")
    print("================================================================================\n")
    return {"summary_file": str(summary_path), "pairs": summary_records}


if __name__ == "__main__":
    run_sih_evaluation()
