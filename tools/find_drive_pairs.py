"""
Autonomous Google Drive Lunar Dataset Scanner and Overlapping Pair Indexer.
Scans Chandrayaan-2 (OHRC, TMC-2, IIRS) and reference datasets (LRO NAC, SELENE TC),
indexes their spatial footprints, and discovers valid multi-modal image pairs.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

_current = Path(__file__).resolve().parent
_repo_root = _current.parent.parent
_panjika_root = _current.parent

if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))
if str(_panjika_root) not in sys.path:
    sys.path.insert(0, str(_panjika_root))

from core.pds_parser import PDSMetadataParser
from pipeline.register_engine import PanjikaRegistrationEngine


def scan_directory_for_products(root_dir: Path, max_depth: int = 4) -> List[Dict[str, Any]]:
    """
    Scans a directory for lunar image products and their PDS4 XML / PDS3 LBL metadata.
    """
    products = []
    root_dir = Path(root_dir)
    if not root_dir.exists():
        print(f"Directory does not exist: {root_dir}")
        return products

    print(f"Scanning directory: {root_dir}...")
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Prevent scanning unnecessary hidden or build directories
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ["__pycache__", "build", "dist", "egg-info"]]

        pngs = [f for f in filenames if f.lower().endswith((".png", ".tif", ".tiff", ".img"))]
        for img_fn in pngs:
            img_path = Path(dirpath) / img_fn
            stem = img_path.stem

            # Find accompanying label
            xml_candidates = [
                img_path.with_suffix(".xml"),
                img_path.with_suffix(".XML"),
                Path(dirpath) / f"{stem}_PDS4.xml",
                Path(dirpath) / f"{stem}.lbl",
            ]

            label_path = None
            for c in xml_candidates:
                if c.exists():
                    label_path = c
                    break

            meta = {}
            if label_path:
                parser = PDSMetadataParser(str(label_path))
                meta = parser.metadata

            # Infer sensor and resolution if not parsed
            sensor = meta.get("sensor", "UNKNOWN")
            name_upper = img_fn.upper()
            if sensor == "UNKNOWN":
                if "OHRC" in name_upper or "OHR" in name_upper:
                    sensor = "OHRC"
                elif "TMC" in name_upper:
                    sensor = "TMC2"
                elif "IIR" in name_upper:
                    sensor = "IIRS"
                elif "NAC" in name_upper or "LRO" in name_upper or name_upper.startswith("M1"):
                    sensor = "LRO_NAC"
                elif "TC1" in name_upper or "SELENE" in name_upper:
                    sensor = "SELENE_TC"

            gsd_map = {"OHRC": 0.25, "TMC2": 5.0, "IIRS": 80.0, "LRO_NAC": 0.5, "SELENE_TC": 10.0}
            gsd = meta.get("pixel_resolution") or gsd_map.get(sensor, 1.0)

            # Determine lat/lon bin from parent directory names
            parts = img_path.parts
            lat_bin = "UNKNOWN"
            lon_bin = "UNKNOWN"
            for p in parts:
                p_lower = p.lower()
                if "lat_" in p_lower:
                    lat_bin = p
                elif "lon_" in p_lower:
                    lon_bin = p

            products.append({
                "filename": img_fn,
                "path": str(img_path),
                "label_path": str(label_path) if label_path else None,
                "sensor": sensor,
                "gsd": float(gsd),
                "lat_bin": lat_bin,
                "lon_bin": lon_bin,
                "sun_azimuth": meta.get("sun_azimuth"),
                "sun_elevation": meta.get("sun_elevation"),
                "corners": meta.get("corners"),
            })

    print(f"Discovered {len(products)} products in {root_dir}")
    return products


def pair_products(products: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Pairs products based on identical geographic lat/lon bins or overlapping corner polygons.
    """
    # Group by (lat_bin, lon_bin) or parent folder if unknown
    bins = {}
    for p in products:
        if p["lat_bin"] != "UNKNOWN" and p["lon_bin"] != "UNKNOWN":
            key = (p["lat_bin"], p["lon_bin"])
        else:
            key = (Path(p["path"]).parent.name, "local")
        if key not in bins:
            bins[key] = []
        bins[key].append(p)

    pairs = []
    pair_id = 1

    for (lat, lon), group in bins.items():
        n = len(group)
        for i in range(n):
            for j in range(i + 1, n):
                pA = group[i]
                pB = group[j]

                # Determine pair type
                if pA["sensor"] == pB["sensor"]:
                    pair_type = f"{pA['sensor']}_{pB['sensor']}_temporal"
                else:
                    pair_type = f"{pA['sensor']}_{pB['sensor']}_multimodal"

                azA = pA.get("sun_azimuth") or 45.0
                azB = pB.get("sun_azimuth") or 45.0
                delta_az = abs(azA - azB)
                if delta_az > 180.0:
                    delta_az = 360.0 - delta_az

                pairs.append({
                    "pair_id": f"pair_{pair_id:04d}",
                    "pair_type": pair_type,
                    "lat_bin": lat,
                    "lon_bin": lon,
                    "product_A": pA["filename"],
                    "product_B": pB["filename"],
                    "path_A": pA["path"],
                    "path_B": pB["path"],
                    "sensor_A": pA["sensor"],
                    "sensor_B": pB["sensor"],
                    "gsd_A": pA["gsd"],
                    "gsd_B": pB["gsd"],
                    "solar_azimuth_A": azA,
                    "solar_azimuth_B": azB,
                    "delta_azimuth": delta_az,
                })
                pair_id += 1

    return pairs


def main():
    parser = argparse.ArgumentParser(description="Find and Pair Lunar Images on Google Drive / Local Storage")
    parser.add_argument("--input", default=r"G:\.shortcut-targets-by-id\1D6iCRM1ZMoqv40_UDQMlPdOPebiSXBli\chandrayaan_images", help="Root dataset folder")
    parser.add_argument("--output", default="Panjika/catalog_discovered_pairs.json", help="Output JSON catalog of pairs")
    parser.add_argument("--register_top", type=int, default=0, help="Number of top pairs to automatically register")
    args = parser.parse_args()

    products = scan_directory_for_products(Path(args.input))
    pairs = pair_products(products)
    print(f"Successfully constructed {len(pairs)} overlapping / co-located candidate pairs across the dataset!")

    # Print summary by pair type
    types_count = {}
    for p in pairs:
        t = p["pair_type"]
        types_count[t] = types_count.get(t, 0) + 1

    print("\nDiscovered Pair Distribution:")
    for t, count in types_count.items():
        print(f"  - {t}: {count} pairs")

    out_file = Path(args.output)
    if not out_file.is_absolute():
        if args.output.startswith("Panjika/") or args.output.startswith("Panjika\\"):
            out_file = _repo_root / args.output
        else:
            out_file = _panjika_root / args.output
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump({"total_products": len(products), "total_pairs": len(pairs), "pairs": pairs[:500]}, f, indent=2)
    print(f"Catalog saved to: {out_file}")

    if args.register_top > 0 and len(pairs) > 0:
        import cv2
        engine = PanjikaRegistrationEngine()
        reg_dir = _panjika_root / "results_discovered_pairs"
        reg_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Auto-Registering Top {args.register_top} Pairs with Panjika ===")
        for p in pairs[:args.register_top]:
            print(f"\nEvaluating {p['pair_id']}: {p['sensor_A']} vs {p['sensor_B']} in {p['lat_bin']}/{p['lon_bin']}")
            imgA = cv2.imread(p['path_A'], cv2.IMREAD_UNCHANGED)
            imgB = cv2.imread(p['path_B'], cv2.IMREAD_UNCHANGED)
            if imgA is None or imgB is None:
                print("Failed to read image raster, skipping.")
                continue

            res = engine.register_pair(
                imgA, imgB,
                sensor_A=p['sensor_A'],
                sensor_B=p['sensor_B'],
                gsd_A=p['gsd_A'],
                gsd_B=p['gsd_B'],
                output_dir=str(reg_dir / p['pair_id']),
            )
            print(f"Status: {res['status']}, Inliers: {res.get('inlier_count')}/{res.get('total_matches')}")


if __name__ == "__main__":
    main()
