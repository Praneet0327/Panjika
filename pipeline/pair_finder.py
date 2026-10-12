"""
Spatial Overlap and Multi-Sensor Pair Finder.
Identifies and ranks overlapping Chandrayaan-2 and reference image pairs based on geographic footprints.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
try:
    from shapely.geometry import Polygon, box
    HAS_SHAPELY = True
except ImportError:
    Polygon = None
    box = None
    HAS_SHAPELY = False


class PairFinder:
    """
    Catalogues products and indexes geometric overlap between:
      - OHRC <-> LRO NAC
      - TMC-2 <-> LRO NAC
      - TMC-2 <-> SELENE TC
      - IIRS <-> TMC-2 / SELENE TC
      - Same-instrument repeat passes
    """

    def __init__(self, manifests: List[Dict[str, Any]]):
        self.manifests = manifests

    @staticmethod
    def _create_polygon(manifest: Dict[str, Any]):
        if HAS_SHAPELY:
            corners = manifest.get("corners")
            if corners and "UL" in corners and "UR" in corners and "LR" in corners and "LL" in corners:
                pts = [corners["UL"], corners["UR"], corners["LR"], corners["LL"]]
                # Points are (lat, lon)
                return Polygon([(p[1], p[0]) for p in pts])
            b = manifest.get("bounds", {})
            if b and b.get("min_lat") is not None and b.get("max_lat") is not None:
                return box(b["min_lon"], b["min_lat"], b["max_lon"], b["max_lat"])
            return None
        else:
            corners = manifest.get("corners")
            if corners and "UL" in corners and "UR" in corners and "LR" in corners and "LL" in corners:
                pts = [corners["UL"], corners["UR"], corners["LR"], corners["LL"]]
                lats = [p[0] for p in pts]
                lons = [p[1] for p in pts]
                return (min(lons), min(lats), max(lons), max(lats))
            b = manifest.get("bounds", {})
            if b and b.get("min_lat") is not None and b.get("max_lat") is not None:
                return (b["min_lon"], b["min_lat"], b["max_lon"], b["max_lat"])
            return None

    def find_overlapping_pairs(self) -> List[Dict[str, Any]]:
        pairs = []
        n = len(self.manifests)
        for i in range(n):
            for j in range(i + 1, n):
                mA, mB = self.manifests[i], self.manifests[j]
                polyA = self._create_polygon(mA)
                polyB = self._create_polygon(mB)

                if polyA is not None and polyB is not None:
                    if HAS_SHAPELY:
                        if polyA.intersects(polyB):
                            intersection = polyA.intersection(polyB)
                            overlap_area = float(intersection.area)
                        else:
                            overlap_area = 0.0
                    else:
                        inter_min_lon = max(polyA[0], polyB[0])
                        inter_min_lat = max(polyA[1], polyB[1])
                        inter_max_lon = min(polyA[2], polyB[2])
                        inter_max_lat = min(polyA[3], polyB[3])
                        if inter_max_lon > inter_min_lon and inter_max_lat > inter_min_lat:
                            overlap_area = float((inter_max_lon - inter_min_lon) * (inter_max_lat - inter_min_lat))
                        else:
                            overlap_area = 0.0

                    if overlap_area > 1e-6:
                        # Compute sun angle delta
                        azA = mA.get("sun_azimuth", 0.0)
                        azB = mB.get("sun_azimuth", 0.0)
                        delta_az = abs(azA - azB)
                        if delta_az > 180.0:
                            delta_az = 360.0 - delta_az

                        pairs.append({
                            "product_A": mA["product_id"],
                            "product_B": mB["product_id"],
                            "sensor_A": mA["sensor"],
                            "sensor_B": mB["sensor"],
                            "manifest_A": mA,
                            "manifest_B": mB,
                            "overlap_area_deg2": overlap_area,
                            "delta_azimuth_deg": delta_az,
                            "gsd_ratio": max(mA["gsd"], mB["gsd"]) / max(1e-4, min(mA["gsd"], mB["gsd"])),
                        })
        # Sort by overlap area descending
        pairs.sort(key=lambda x: -x["overlap_area_deg2"])
        return pairs

