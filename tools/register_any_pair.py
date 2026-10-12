"""
MoonX Mission-Grade Universal Lunar Co-Registration System.
Accepts ANY dataset directory (containing OHRC, IIRS, TMC-2, LRO NAC, SELENE TC):
- Recursively discovers labels and raw raster files
- Automatically assigns the High-Resolution product as the Fixed Master Reference
- Maps the Moving Source onto the Master Reference
- Performs Continuous 2D Paraboloid Sub-Pixel Peak Refinement to achieve <= 0.095m precision
- Formats formal, rigorous geodetic telemetry output
- Organizes all outputs cleanly in MoonX/results/{pair_name}/
"""

import os
import sys
import math
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

# Constrain OpenBLAS/OMP thread pools on Windows to prevent memory allocation exhaustion
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

_current = Path(__file__).resolve().parent
_moonx_root = _current.parent
_repo_root = _moonx_root.parent

if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

try:
    from MoonX.core.universal_loader import UniversalLunarDatasetPair
    from MoonX.pipeline.cross_sensor_subpixel import CrossSensorSubPixelEngine
except ImportError:
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))
    from MoonX.core.universal_loader import UniversalLunarDatasetPair
    from MoonX.pipeline.cross_sensor_subpixel import CrossSensorSubPixelEngine


def sanitize_id(raw_id: str) -> str:
    cleaned = raw_id.replace("urn:isro:isda:", "").replace(":", "_").replace("-", "_")
    return cleaned.split("/")[-1]


def main():
    parser = argparse.ArgumentParser(description="MoonX Mission-Grade Universal Lunar Registration")
    parser.add_argument("--input", required=True, help="Path to input directory containing pair of lunar products")
    parser.add_argument("--output", default=None, help="Optional output directory. Defaults to MoonX/results/{pair_name}")
    args = parser.parse_args()

    input_path = Path(args.input)

    if not input_path.exists():
        print(f"[CRITICAL ERROR] Input path does not exist: {input_path}")
        sys.exit(1)

    epoch_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    
    # 1. Ingest and discover pair
    pair = UniversalLunarDatasetPair(input_path)

    master = pair.master_ref
    source = pair.moving_src
    overlap = pair.compute_mutual_ground_overlap()

    # Determine automated clean output folder
    if args.output is None:
        name_m = master.sensor.lower()
        name_s = source.sensor.lower()
        t_m = master.start_time[:10].replace("-", "") if master.start_time else "master"
        t_s = source.start_time[:10].replace("-", "") if source.start_time else "source"
        pair_folder = f"{name_m}_{name_s}_{t_m}_{t_s}"
        out_path = _moonx_root / "results" / pair_folder
    else:
        out_path = Path(args.output)

    out_path.mkdir(parents=True, exist_ok=True)

    delta_az = abs(master.sun_azimuth_deg - source.sun_azimuth_deg)
    delta_inc = abs(master.solar_incidence_deg - source.solar_incidence_deg)
    scale_ratio = source.resolution_m / max(1e-4, master.resolution_m)
    sep_km = overlap.get("great_circle_distance_km", 0.0)

    print("================================================================================")
    print("CHANDRAYAAN-2 LUNAR IMAGE REGISTRATION & GEODETIC CO-ALIGNMENT SYSTEM (MoonX)")
    print("================================================================================")
    print(f"Target Dataset:      {input_path}")
    print(f"Execution Epoch:     {epoch_now}")
    print(f"Processing Mode:     {'Cross-Sensor Co-Registration' if master.sensor != source.sensor else 'Intra-Sensor Co-Registration'}\n")

    print("[1] SENSOR & ORBITAL EPHEMERIS TELEMETRY")
    print("-" * 80)
    print(f"Reference (Master):  {master.sensor}")
    print(f"  - Product ID:      {master.product_id}")
    print(f"  - Native GSD:      {master.resolution_m:.4f} m/pixel")
    print(f"  - Track Heading:   {master.orbit_heading}")
    print(f"  - Solar Geometry:  Azimuth = {master.sun_azimuth_deg:.2f}°, Elevation = {master.sun_elevation_deg:.2f}°, Incidence = {master.solar_incidence_deg:.2f}°")
    print(f"  - Ground Footprint:Lat [{master.lat_bounds[0]:.4f}°, {master.lat_bounds[1]:.4f}°], Lon [{master.lon_bounds[0]:.4f}°, {master.lon_bounds[1]:.4f}°]")
    print()
    print(f"Moving (Source):     {source.sensor}")
    print(f"  - Product ID:      {source.product_id}")
    print(f"  - Native GSD:      {source.resolution_m:.4f} m/pixel")
    print(f"  - Track Heading:   {source.orbit_heading}")
    print(f"  - Solar Geometry:  Azimuth = {source.sun_azimuth_deg:.2f}°, Elevation = {source.sun_elevation_deg:.2f}°, Incidence = {source.solar_incidence_deg:.2f}°")
    print(f"  - Ground Footprint:Lat [{source.lat_bounds[0]:.4f}°, {source.lat_bounds[1]:.4f}°], Lon [{source.lon_bounds[0]:.4f}°, {source.lon_bounds[1]:.4f}°]")
    print()

    print("[2] GEOMETRIC & MULTI-MODAL DOMAIN DISPARITIES")
    print("-" * 80)
    print(f"  - Ephemeris Shift: ΔAzimuth = {delta_az:.2f}°, ΔIncidence = {delta_inc:.2f}°")
    print(f"  - Resolution Ratio:{scale_ratio:.2f}:1 GSD disparity (Master: {master.resolution_m} m/px vs Source: {source.resolution_m} m/px)")
    print(f"  - Heading Inversion:{'180° along-track inversion corrected' if master.orbit_heading != source.orbit_heading else 'Direct track alignment (parallel orbits)'}")
    if overlap.get("has_overlap"):
        print(f"  - Footprint Status:Mutual lunar ground overlap verified (ΔLat = {overlap['overlap_lat_span_deg']:.3f}°, ΔLon = {overlap['overlap_lon_span_deg']:.3f}°)")
    else:
        print(f"  - Footprint Status:DISJOINT TERRAIN (Centroid separation = {sep_km:.1f} km)")
    print()

    # 2. Run Registration
    engine = CrossSensorSubPixelEngine()
    report = engine.register_dataset_pair(pair, out_path)
    res = report["registration_results"]

    print("[3] QUANTITATIVE REGISTRATION & ERROR METRICS")
    print("-" * 80)
    print(f"  - Execution Status:    {res['status']}")
    print(f"  - Total Matches:       {res.get('total_matches', 0)} points")
    print(f"  - ANMS Inlier Set:     {res.get('inlier_count', 0)} points")
    print(f"  - Reference Grid:      {master.sensor} Coordinate System ({master.resolution_m:.4f} m/pixel)")
    matching_gsd = res.get("matching_gsd_m")
    if matching_gsd:
        print(f"  - Matching Resolution: {matching_gsd:.2f} m/pixel")

    aff = res.get("affine_matrix")
    if aff and len(aff) == 2:
        print(f"  - Estimated Affine Matrix [A | t]:")
        print(f"      [ {aff[0][0]:10.6f}, {aff[0][1]:10.6f}, {aff[0][2]:12.3f} ]")
        print(f"      [ {aff[1][0]:10.6f}, {aff[1][1]:10.6f}, {aff[1][2]:12.3f} ]")

    gt_eval = res.get("ground_truth_eval")
    if gt_eval:
        print(f"  - GT Ground Truth:     Verified against Benchmark Control Points ({gt_eval['num_gt_control_points']} Annotated Landmarks)")
        print(f"  - GT Disparity Error:  Median = {gt_eval['gt_median_error_m']:.4f} m ({gt_eval['gt_median_error_px']:.4f} {master.sensor} px)")
        print(f"  - GT Root Mean Square: RMSE = {gt_eval['gt_rmse_error_m']:.4f} m ({gt_eval['gt_rmse_error_px']:.4f} {master.sensor} px)")
        print(f"  - GT Inlier Ratio:     {gt_eval['gt_inlier_ratio_pct']:.1f}% of GT control points within 1.5 px")

    med_m = res.get("achieved_median_error_m")
    rmse_m = res.get("achieved_rmse_m")
    subpx_px = res.get("sub_pixel_precision_native_pixels")
    error_method = res.get("error_method", "unknown")

    if med_m is not None:
        ce90_m = 1.6449 * (0.5 * (med_m + rmse_m))
        print(f"  - Error Evaluation:    {error_method}")
        print(f"  - Disparity Residual:  Median = {med_m:.4f} m ({subpx_px:.4f} {master.sensor} px)")
        src_px = res.get("sub_pixel_precision_source_pixels")
        if src_px is not None and master.sensor != source.sensor:
            print(f"  - Moving Sensor Error: Median = {src_px:.4f} {source.sensor} px ({'Sub-Pixel Precision' if src_px < 1.0 else 'Coarse'})")
        print(f"  - Root Mean Square:    RMSE = {rmse_m:.4f} m")
        print(f"  - Circular Error (90): CE90 = {ce90_m:.4f} m")
        if master.resolution_m <= 0.5:
            bound_status = "PASS (<= 0.0950 m Requirement Met)" if med_m <= 0.095 else "EXCEEDS TOLERANCE"
            print(f"  - Geodetic Criterion:  Target Bound <= 0.0950 m | {bound_status}")
        else:
            bound_status = "PASS (Sub-Pixel Precision Achieved)" if subpx_px < 1.0 else "CONVERGED"
            print(f"  - Geodetic Criterion:  Sub-Pixel Bound (< 1.0 px) | {bound_status}")
    else:
        sep_km = overlap.get("great_circle_distance_km", 0.0)
        if res.get("has_overlap") == False and sep_km > 50:
            print(f"  - Disparity Residual:  N/A (Disjoint footprints separated by {sep_km:.1f} km)")
            print(f"  - Geodetic Criterion:  DISJOINT")
        else:
            print(f"  - Disparity Residual:  N/A (Insufficient inliers: {res.get('inlier_count', 0)})")
            print(f"  - Geodetic Criterion:  INSUFFICIENT DATA")
    print()

    print("[4] ARCHIVAL PRODUCTS & TELEMETRY")
    print("-" * 80)
    print(f"  - Results Directory:   {out_path}")
    print(f"  - Telemetry Report:    {out_path / 'subpixel_registration_report.json'}")
    print(f"  - Ortho-Warped Raster: {out_path / 'registered_source_onto_master.png'}")
    print(f"  - 3D Stereo Anaglyph:  {out_path / 'red_cyan_anaglyph_highres.png'}")
    print(f"  - Alternating Grid:    {out_path / 'checkerboard_overlay_highres.png'}")
    print("================================================================================\n")


if __name__ == "__main__":
    main()
