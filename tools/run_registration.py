"""
Command-Line Entry Point for Registering Any Lunar Image Pair.
Usage:
    python -m tools.run_registration --source <path> --reference <path> --output <dir>
"""

import argparse
import json
import sys
import cv2
from pathlib import Path

_current = Path(__file__).resolve().parent
_repo_root = _current.parent.parent
_panjika_root = _current.parent

if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))
if str(_panjika_root) not in sys.path:
    sys.path.insert(0, str(_panjika_root))

try:
    from pipeline.register_engine import PanjikaRegistrationEngine
except (ModuleNotFoundError, ImportError):
    from ..pipeline.register_engine import PanjikaRegistrationEngine


def main():
    parser = argparse.ArgumentParser(description="Panjika Lunar Image Registration CLI")
    parser.add_argument("--source", required=True, help="Path to moving source image (OHRC/TMC-2/IIRS)")
    parser.add_argument("--reference", required=True, help="Path to reference image (LRO NAC/SELENE)")
    parser.add_argument("--sensor_src", default="OHRC", help="Sensor name of source (OHRC, TMC2, IIRS)")
    parser.add_argument("--sensor_ref", default="LRO_NAC", help="Sensor name of reference (LRO_NAC, SELENE_TC)")
    parser.add_argument("--gsd_src", type=float, default=0.25, help="GSD of source in meters/pixel")
    parser.add_argument("--gsd_ref", type=float, default=0.5, help="GSD of reference in meters/pixel")
    parser.add_argument("--output", default="./panjika_output", help="Directory to save registered products")
    args = parser.parse_args()

    img_src = cv2.imread(args.source, cv2.IMREAD_UNCHANGED)
    img_ref = cv2.imread(args.reference, cv2.IMREAD_UNCHANGED)

    if img_src is None or img_ref is None:
        print(f"Error loading images: source={img_src is not None}, ref={img_ref is not None}")
        return

    engine = PanjikaRegistrationEngine()
    print("=== Running Panjika Registration Pipeline ===")
    results = engine.register_pair(
        img_src,
        img_ref,
        sensor_A=args.sensor_src,
        sensor_B=args.sensor_ref,
        gsd_A=args.gsd_src,
        gsd_B=args.gsd_ref,
        output_dir=args.output,
    )

    val = results.get("held_out_validation", {})
    rmse_m = val.get("held_out_rmse_m")
    med_m = val.get("held_out_median_m")
    subpx = val.get("within_1_pixel_pct")

    rmse_str = f"{rmse_m:.3f} meters" if isinstance(rmse_m, (int, float)) else str(rmse_m)
    med_str = f"{med_m:.3f} meters" if isinstance(med_m, (int, float)) else str(med_m)
    subpx_str = f"{subpx:.1f}%" if isinstance(subpx, (int, float)) else str(subpx)

    print(f"Status: {results['status']}")
    print(f"Inliers: {results.get('inlier_count')} / {results.get('total_matches')}")
    print(f"Held-out RMSE: {rmse_str}")
    print(f"Held-out Median: {med_str}")
    print(f"Sub-pixel (<1.0 px): {subpx_str}")
    print(f"Outputs written to: {args.output}")


if __name__ == "__main__":
    main()
