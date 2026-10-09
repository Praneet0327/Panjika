"""
Universal PDS4 (ISRO Chandrayaan-2) and PDS3 (NASA LRO / JAXA SELENE) Metadata Parser.
Extracts solar illumination angles, ephemeris, pixel resolution, footprints, and raster properties.
"""

import os
import re
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple


class PDSMetadataParser:
    """
    Parses metadata from PDS4 XML (Chandrayaan-2 OHRC, TMC-2, IIRS)
    and PDS3 LBL (LRO NAC, SELENE TC/MI) files.
    """

    def __init__(self, label_path: str):
        self.label_path = str(label_path)
        self.path_obj = Path(label_path)
        self.metadata: Dict[str, Any] = {}
        self.is_pds4: bool = False
        self.is_pds3: bool = False
        self._parse()

    def _parse(self):
        if not os.path.exists(self.label_path):
            self.metadata = self._fallback_defaults()
            return

        # Check file extension or content to determine format
        suffix = self.path_obj.suffix.lower()
        if suffix in [".xml"]:
            self.is_pds4 = True
            self._parse_pds4()
        elif suffix in [".lbl", ".pvl"] or "IMG" in self.path_obj.name:
            self.is_pds3 = True
            self._parse_pds3()
        else:
            # Inspect first 1024 bytes
            try:
                with open(self.label_path, "r", encoding="utf-8", errors="ignore") as f:
                    header = f.read(1024)
                if "<?xml" in header or "<Product_Observational" in header:
                    self.is_pds4 = True
                    self._parse_pds4()
                else:
                    self.is_pds3 = True
                    self._parse_pds3()
            except Exception:
                self.metadata = self._fallback_defaults()

    def _find_text(self, root: ET.Element, tag_name: str) -> Optional[str]:
        """Finds text in XML tree ignoring namespaces."""
        tag_lower = tag_name.lower()
        for elem in root.iter():
            clean_tag = elem.tag.split("}")[-1].lower()
            if clean_tag == tag_lower and elem.text:
                return elem.text.strip()
        return None

    def _parse_pds4(self):
        try:
            tree = ET.parse(self.label_path)
            root = tree.getroot()

            # Identification & instrument
            product_id = self._find_text(root, "logical_identifier") or self.path_obj.stem
            inst_name = (self._find_text(root, "instrument_name") or 
                         self._find_text(root, "instrument_id") or "")
            inst_name_upper = inst_name.upper()

            # Infer sensor type
            full_str = f"{self.path_obj.name}_{product_id}".upper()
            if "OHR" in full_str or "OHRC" in inst_name_upper:
                sensor = "OHRC"
                default_res = 0.25
            elif "TMC" in full_str or "TMC2" in inst_name_upper or "TMC-2" in inst_name_upper:
                sensor = "TMC2"
                default_res = 5.0
            elif "IIR" in full_str or "IIRS" in inst_name_upper:
                sensor = "IIRS"
                default_res = 80.0
            elif "NAC" in full_str or "LRO" in full_str:
                sensor = "LRO_NAC"
                default_res = 0.5
            elif "TC" in full_str or "SELENE" in full_str or "KAGUYA" in full_str:
                sensor = "SELENE_TC"
                default_res = 10.0
            else:
                sensor = "UNKNOWN"
                default_res = 1.0

            # Illumination angles (support standard PDS4 and ISRO tag variants)
            inc = (self._find_text(root, "incidence_angle") or 
                   self._find_text(root, "solar_incidence_angle") or
                   self._find_text(root, "solar_incidence_angle_in_degree") or
                   self._find_text(root, "solar_incidence"))
            em = self._find_text(root, "emission_angle")
            phase = self._find_text(root, "phase_angle")
            az = (self._find_text(root, "sub_solar_azimuth") or 
                  self._find_text(root, "solar_azimuth") or
                  self._find_text(root, "sun_azimuth") or
                  self._find_text(root, "sun_azimuth_in_degree"))
            el = (self._find_text(root, "solar_elevation") or
                  self._find_text(root, "sun_elevation") or
                  self._find_text(root, "sun_elevation_in_degree"))

            incidence_angle = float(inc) if inc else 45.0
            emission_angle = float(em) if em else 0.0
            phase_angle = float(phase) if phase else abs(incidence_angle - emission_angle)
            sun_azimuth = float(az) if az else 45.0
            sun_elevation = float(el) if el else max(0.0, 90.0 - incidence_angle)

            # Spatial resolution / GSD
            res_str = (self._find_text(root, "pixel_resolution") or 
                       self._find_text(root, "resolution_in_meter") or
                       self._find_text(root, "ground_sampling_distance") or
                       self._find_text(root, "spatial_resolution"))
            pixel_res = float(res_str) if res_str else default_res

            # Spacecraft altitude
            alt_str = (self._find_text(root, "spacecraft_altitude") or 
                       self._find_text(root, "spacecraft_altitude_in_km") or 
                       self._find_text(root, "altitude"))
            altitude = float(alt_str) if alt_str else 100.0

            # Orbit heading
            heading = (self._find_text(root, "orbit_limb_direction") or
                       self._find_text(root, "orbit_direction") or
                       self._find_text(root, "heading") or "Descending")

            # Geographic bounds
            min_lat = self._find_text(root, "minimum_latitude") or self._find_text(root, "lower_left_latitude")
            max_lat = self._find_text(root, "maximum_latitude") or self._find_text(root, "upper_right_latitude")
            min_lon = self._find_text(root, "minimum_longitude") or self._find_text(root, "lower_left_longitude")
            max_lon = self._find_text(root, "maximum_longitude") or self._find_text(root, "upper_right_longitude")

            # Corner points (lat/lon)
            ul_lat = self._find_text(root, "upper_left_latitude") or self._find_text(root, "topleft_latitude") or self._find_text(root, "topleft_latitude_refined")
            ul_lon = self._find_text(root, "upper_left_longitude") or self._find_text(root, "topleft_longitude") or self._find_text(root, "topleft_longitude_refined")
            ur_lat = self._find_text(root, "upper_right_latitude") or self._find_text(root, "topright_latitude") or self._find_text(root, "topright_latitude_refined")
            ur_lon = self._find_text(root, "upper_right_longitude") or self._find_text(root, "topright_longitude") or self._find_text(root, "topright_longitude_refined")
            lr_lat = self._find_text(root, "lower_right_latitude") or self._find_text(root, "bottomright_latitude") or self._find_text(root, "bottomright_latitude_refined")
            lr_lon = self._find_text(root, "lower_right_longitude") or self._find_text(root, "bottomright_longitude") or self._find_text(root, "bottomright_longitude_refined")
            ll_lat = self._find_text(root, "lower_left_latitude") or self._find_text(root, "bottomleft_latitude") or self._find_text(root, "bottomleft_latitude_refined")
            ll_lon = self._find_text(root, "lower_left_longitude") or self._find_text(root, "bottomleft_longitude") or self._find_text(root, "bottomleft_longitude_refined")

            # Projected Cartesian Easting/Northing meters
            ul_en_lat = self._find_text(root, "topleft_latitude_en") or self._find_text(root, "topleft_latitude_refined_en")
            ul_en_lon = self._find_text(root, "topleft_longitude_en") or self._find_text(root, "topleft_longitude_refined_en")
            ur_en_lat = self._find_text(root, "topright_latitude_en") or self._find_text(root, "topright_latitude_refined_en")
            ur_en_lon = self._find_text(root, "topright_longitude_en") or self._find_text(root, "topright_longitude_refined_en")
            lr_en_lat = self._find_text(root, "bottomright_latitude_en") or self._find_text(root, "bottomright_latitude_refined_en")
            lr_en_lon = self._find_text(root, "bottomright_longitude_en") or self._find_text(root, "bottomright_longitude_refined_en")
            ll_en_lat = self._find_text(root, "bottomleft_latitude_en") or self._find_text(root, "bottomleft_latitude_refined_en")
            ll_en_lon = self._find_text(root, "bottomleft_longitude_en") or self._find_text(root, "bottomleft_longitude_refined_en")

            corners = None
            if ul_lat and ul_lon and ur_lat and ur_lon and lr_lat and lr_lon and ll_lat and ll_lon:
                corners = {
                    "UL": (float(ul_lat), float(ul_lon)),
                    "UR": (float(ur_lat), float(ur_lon)),
                    "LR": (float(lr_lat), float(lr_lon)),
                    "LL": (float(ll_lat), float(ll_lon)),
                }

            cartesian_corners = None
            if ul_en_lat and ul_en_lon and ur_en_lat and ur_en_lon and lr_en_lat and lr_en_lon and ll_en_lat and ll_en_lon:
                cartesian_corners = {
                    "UL": (float(ul_en_lat), float(ul_en_lon)),
                    "UR": (float(ur_en_lat), float(ur_en_lon)),
                    "LR": (float(lr_en_lat), float(lr_en_lon)),
                    "LL": (float(ll_en_lat), float(ll_en_lon)),
                }

            # Image dimensions
            lines = self._find_text(root, "lines") or self._find_text(root, "raw_no_of_scan") or self._find_text(root, "raw_qube_image_height")
            samples = (self._find_text(root, "line_samples") or 
                       self._find_text(root, "samples") or 
                       self._find_text(root, "image_width") or
                       self._find_text(root, "raw_no_of_pix") or
                       self._find_text(root, "raw_qube_image_width"))

            self.metadata = {
                "format": "PDS4",
                "product_id": str(product_id),
                "sensor": sensor,
                "instrument_name": inst_name,
                "sun_azimuth": sun_azimuth,
                "sun_elevation": sun_elevation,
                "incidence_angle": incidence_angle,
                "emission_angle": emission_angle,
                "phase_angle": phase_angle,
                "pixel_resolution": pixel_res,
                "altitude": altitude,
                "orbit_heading": heading,
                "bounds": {
                    "min_lat": float(min_lat) if min_lat else None,
                    "max_lat": float(max_lat) if max_lat else None,
                    "min_lon": float(min_lon) if min_lon else None,
                    "max_lon": float(max_lon) if max_lon else None,
                },
                "corners": corners,
                "cartesian_corners": cartesian_corners,
                "dimensions": {
                    "lines": int(lines) if lines else None,
                    "samples": int(samples) if samples else None,
                },
                "label_path": self.label_path,
            }
        except Exception as e:
            self.metadata = self._fallback_defaults(error=str(e))

    def _parse_pds3(self):
        """Parses PVL / PDS3 key-value pairs."""
        try:
            pvl_dict = {}
            with open(self.label_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("/*"):
                        continue
                    if "=" in line:
                        parts = line.split("=", 1)
                        k = parts[0].strip().upper()
                        v = parts[1].strip().strip('"').strip("'").rstrip(";")
                        # Strip units like <DEGREES> or <KM>
                        v_clean = re.sub(r"<[^>]+>", "", v).strip()
                        pvl_dict[k] = v_clean
                    if line == "END":
                        break

            inst_id = pvl_dict.get("INSTRUMENT_ID", "").upper()
            inst_name = pvl_dict.get("INSTRUMENT_NAME", "").upper()
            prod_id = pvl_dict.get("PRODUCT_ID", self.path_obj.stem)

            full_str = f"{self.path_obj.name}_{prod_id}_{inst_id}_{inst_name}".upper()
            if "NAC" in full_str or "LROC" in full_str:
                sensor = "LRO_NAC"
                default_res = 0.5
            elif "TC" in full_str or "SELENE" in full_str or "KAGUYA" in full_str:
                sensor = "SELENE_TC"
                default_res = 10.0
            elif "MI" in full_str:
                sensor = "SELENE_MI"
                default_res = 20.0
            elif "OHR" in full_str:
                sensor = "OHRC"
                default_res = 0.25
            elif "TMC" in full_str:
                sensor = "TMC2"
                default_res = 5.0
            elif "IIR" in full_str:
                sensor = "IIRS"
                default_res = 80.0
            else:
                sensor = "UNKNOWN"
                default_res = 1.0

            # Illumination angles
            inc = pvl_dict.get("INCIDENCE_ANGLE")
            em = pvl_dict.get("EMISSION_ANGLE")
            phase = pvl_dict.get("PHASE_ANGLE")
            az = pvl_dict.get("SUB_SOLAR_AZIMUTH") or pvl_dict.get("SOLAR_AZIMUTH")

            incidence_angle = float(inc) if inc else 45.0
            emission_angle = float(em) if em else 0.0
            phase_angle = float(phase) if phase else abs(incidence_angle - emission_angle)
            sun_azimuth = float(az) if az else 45.0
            sun_elevation = max(0.0, 90.0 - incidence_angle)

            # Resolution
            res_val = (pvl_dict.get("PIXEL_RESOLUTION") or 
                       pvl_dict.get("SPATIAL_RESOLUTION") or 
                       pvl_dict.get("MAP_SCALE"))
            pixel_res = float(res_val) if res_val else default_res

            # Geographic bounds
            min_lat = pvl_dict.get("MINIMUM_LATITUDE")
            max_lat = pvl_dict.get("MAXIMUM_LATITUDE")
            min_lon = pvl_dict.get("WESTERNMOST_LONGITUDE") or pvl_dict.get("MINIMUM_LONGITUDE")
            max_lon = pvl_dict.get("EASTERNMOST_LONGITUDE") or pvl_dict.get("MAXIMUM_LONGITUDE")

            # Corners
            ul_lat = pvl_dict.get("UPPER_LEFT_LATITUDE")
            ul_lon = pvl_dict.get("UPPER_LEFT_LONGITUDE")
            ur_lat = pvl_dict.get("UPPER_RIGHT_LATITUDE")
            ur_lon = pvl_dict.get("UPPER_RIGHT_LONGITUDE")
            lr_lat = pvl_dict.get("LOWER_RIGHT_LATITUDE")
            lr_lon = pvl_dict.get("LOWER_RIGHT_LONGITUDE")
            ll_lat = pvl_dict.get("LOWER_LEFT_LATITUDE")
            ll_lon = pvl_dict.get("LOWER_LEFT_LONGITUDE")

            corners = None
            if ul_lat and ul_lon and ur_lat and ur_lon and lr_lat and lr_lon and ll_lat and ll_lon:
                corners = {
                    "UL": (float(ul_lat), float(ul_lon)),
                    "UR": (float(ur_lat), float(ur_lon)),
                    "LR": (float(lr_lat), float(lr_lon)),
                    "LL": (float(ll_lat), float(ll_lon)),
                }

            lines = pvl_dict.get("LINES") or pvl_dict.get("FILE_RECORDS")
            samples = pvl_dict.get("LINE_SAMPLES") or pvl_dict.get("RECORD_BYTES")

            self.metadata = {
                "format": "PDS3",
                "product_id": str(prod_id),
                "sensor": sensor,
                "instrument_name": inst_id or inst_name,
                "sun_azimuth": sun_azimuth,
                "sun_elevation": sun_elevation,
                "incidence_angle": incidence_angle,
                "emission_angle": emission_angle,
                "phase_angle": phase_angle,
                "pixel_resolution": pixel_res,
                "altitude": float(pvl_dict.get("SPACECRAFT_ALTITUDE", 100.0)),
                "bounds": {
                    "min_lat": float(min_lat) if min_lat else None,
                    "max_lat": float(max_lat) if max_lat else None,
                    "min_lon": float(min_lon) if min_lon else None,
                    "max_lon": float(max_lon) if max_lon else None,
                },
                "corners": corners,
                "dimensions": {
                    "lines": int(lines) if lines else None,
                    "samples": int(samples) if samples else None,
                },
                "label_path": self.label_path,
            }
        except Exception as e:
            self.metadata = self._fallback_defaults(error=str(e))

    def _fallback_defaults(self, error: Optional[str] = None) -> Dict[str, Any]:
        return {
            "format": "UNKNOWN",
            "product_id": self.path_obj.stem,
            "sensor": "UNKNOWN",
            "sun_azimuth": 45.0,
            "sun_elevation": 10.0,
            "incidence_angle": 80.0,
            "emission_angle": 0.0,
            "phase_angle": 80.0,
            "pixel_resolution": 1.0,
            "altitude": 100.0,
            "bounds": {"min_lat": None, "max_lat": None, "min_lon": None, "max_lon": None},
            "corners": None,
            "dimensions": {"lines": None, "samples": None},
            "label_path": self.label_path,
            "error": error,
        }

    def get_solar_vector(self) -> List[float]:
        """
        Returns normalized 4D solar vector:
        [sin(az), cos(az), sin(el), cos(inc)]
        """
        az_rad = math.radians(self.metadata.get("sun_azimuth", 45.0))
        el_rad = math.radians(self.metadata.get("sun_elevation", 10.0))
        inc_rad = math.radians(self.metadata.get("incidence_angle", 80.0))

        return [
            math.sin(az_rad),
            math.cos(az_rad),
            math.sin(el_rad),
            math.cos(inc_rad),
        ]

    def get_spatial_center(self) -> Optional[Tuple[float, float]]:
        """Returns (center_lat, center_lon) if bounds or corners are available."""
        b = self.metadata.get("bounds", {})
        if (b.get("min_lat") is not None and b.get("max_lat") is not None and
            b.get("min_lon") is not None and b.get("max_lon") is not None):
            return (
                0.5 * (b["min_lat"] + b["max_lat"]),
                0.5 * (b["min_lon"] + b["max_lon"]),
            )
        c = self.metadata.get("corners")
        if c:
            lats = [pt[0] for pt in c.values()]
            lons = [pt[1] for pt in c.values()]
            return (sum(lats) / len(lats), sum(lons) / len(lons))
        return None
