"""
Universal PDS Dataset Loader & Auto-Discovery Engine for Chandrayaan-2 & Lunar Missions.
Recursively traverses arbitrary directory structures, parses PDS4/PDS3 labels (XML/LBL/HDR),
discovers raw rasters (.img, .qub, .cub, .png, .tif), and automatically designates:
- Fixed Master Reference (higher spatial resolution, e.g. OHRC 0.25m)
- Moving Source (lower spatial resolution, e.g. IIRS 69m, TMC-2 5m)
"""

import sys
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import cv2


class UniversalLunarProduct:
    """Represents a discovered lunar dataset product with parsed metadata."""

    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.xml_path: Optional[Path] = None
        self.raw_data_path: Optional[Path] = None
        self.browse_path: Optional[Path] = None
        self.geometry_path: Optional[Path] = None
        self.hdr_path: Optional[Path] = None
        
        self.sensor: str = "UNKNOWN"
        self.product_id: str = root_dir.name
        self.resolution_m: float = 1.0
        self.start_time: str = ""
        self.sun_azimuth_deg: float = 0.0
        self.sun_elevation_deg: float = 45.0
        self.solar_incidence_deg: float = 45.0
        self.lat_bounds: List[float] = [-90.0, 90.0]
        self.lon_bounds: List[float] = [0.0, 360.0]
        self.orbit_heading: str = "Descending"  # Descending (N->S) or Ascending (S->N)
        self.lines: int = 0
        self.samples: int = 0
        self.bands: int = 1
        self.data_type: str = "UnsignedByte"
        self.offset: int = 0
        self.corners: dict = {}
        
        self._discover_and_parse()

    def _discover_and_parse(self):
        # 1. Discover XMLs
        xmls = list(self.root_dir.rglob("*.xml"))
        # Prefer non-browse XML
        data_xmls = [x for x in xmls if "_b_brw_" not in x.name and "_g_grd_" not in x.name]
        self.xml_path = data_xmls[0] if data_xmls else (xmls[0] if xmls else None)

        # 2. Discover Browse
        pngs = list(self.root_dir.rglob("*.png"))
        brw_pngs = [p for p in pngs if "_b_brw_" in p.name or "browse" in str(p).lower()]
        self.browse_path = brw_pngs[0] if brw_pngs else (pngs[0] if pngs else None)

        # 3. Discover Raw Data (.img, .qub, .cub, .tif)
        raw_candidates = list(self.root_dir.rglob("*.img")) + list(self.root_dir.rglob("*.qub")) + list(self.root_dir.rglob("*.cub")) + list(self.root_dir.rglob("*.tif"))
        data_raw = [r for r in raw_candidates if "browse" not in str(r).lower()]
        self.raw_data_path = data_raw[0] if data_raw else None

        # 4. Discover Geometry (.csv, .tab)
        geoms = list(self.root_dir.rglob("*.csv")) + list(self.root_dir.rglob("*.tab"))
        self.geometry_path = geoms[0] if geoms else None

        # 5. Discover ENVI HDR (.hdr)
        hdrs = list(self.root_dir.rglob("*.hdr"))
        self.hdr_path = hdrs[0] if hdrs else None

        # Parse metadata — XML for geospatial/solar, HDR for array dimensions.
        # BOTH are read when available (HDR has lines/samples/bands that XML lacks).
        if self.xml_path and self.xml_path.exists():
            self._parse_xml(self.xml_path)
        if self.hdr_path and self.hdr_path.exists():
            self._parse_hdr(self.hdr_path)

        # Infer sensor if still unknown
        if self.sensor == "UNKNOWN":
            name_lower = self.root_dir.name.lower()
            if "ohr" in name_lower:
                self.sensor = "OHRC"
                self.resolution_m = 0.25
            elif "iir" in name_lower:
                self.sensor = "IIRS"
                self.resolution_m = 69.04
                self.bands = 256
            elif "tmc" in name_lower:
                self.sensor = "TMC2"
                self.resolution_m = 5.0
            elif "nac" in name_lower or "lro" in name_lower:
                self.sensor = "LRO_NAC"
                self.resolution_m = 0.5
            elif "tc" in name_lower or "selene" in name_lower:
                self.sensor = "SELENE_TC"
                self.resolution_m = 10.0

    def _parse_xml(self, xml_p: Path):
        try:
            tree = ET.parse(xml_p)
            root = tree.getroot()
            data = {}
            for el in root.iter():
                tag = el.tag.split("}")[-1]
                txt = (el.text or "").strip()
                if txt:
                    data[tag] = txt

            # Parse PDS4 array structure directly (lines, samples, bands, data_type, offset)
            for arr in root.iter():
                atag = arr.tag.split("}")[-1]
                if "Array" in atag:
                    for child in arr:
                        ctag = child.tag.split("}")[-1]
                        if ctag == "offset" and child.text:
                            self.offset = int(child.text.strip())
                        elif ctag == "data_type" and child.text:
                            self.data_type = child.text.strip()
                        elif ctag == "Axis_Array":
                            ax_name, ax_elem = "", 0
                            for ax in child:
                                axtag = ax.tag.split("}")[-1]
                                if axtag == "axis_name" and ax.text:
                                    ax_name = ax.text.strip().lower()
                                elif axtag == "elements" and ax.text:
                                    ax_elem = int(ax.text.strip())
                            if "line" in ax_name:
                                self.lines = ax_elem
                            elif "sample" in ax_name:
                                self.samples = ax_elem
                            elif "band" in ax_name:
                                self.bands = ax_elem

            self.product_id = data.get("logical_identifier", data.get("title", data.get("job_id", self.root_dir.name)))
            self.start_time = data.get("start_date_time", data.get("start_time_utc", ""))
            
            # Resolution
            res_val = data.get("pixel_resolution") or data.get("resolution_in_meter")
            if res_val:
                self.resolution_m = float(res_val)
            
            # Solar ephemeris
            az_val = data.get("sun_azimuth") or data.get("sun_azimuth_in_degree") or data.get("solar_azimuth")
            if az_val:
                self.sun_azimuth_deg = float(az_val)
            el_val = data.get("sun_elevation") or data.get("sun_elevation_in_degree") or data.get("solar_elevation")
            if el_val:
                self.sun_elevation_deg = float(el_val)
            inc_val = data.get("solar_incidence") or data.get("solar_incidence_angle_in_degree") or data.get("incidence_angle")
            if inc_val:
                self.solar_incidence_deg = float(inc_val)
            else:
                self.solar_incidence_deg = max(0.0, 90.0 - self.sun_elevation_deg)

            # Coordinates — use ALL four corners to get true bounding box.
            ul_lat = float(data.get("upper_left_latitude") or data.get("topleft_latitude") or data.get("topleft_latitude_refined", -90.0))
            ll_lat = float(data.get("lower_left_latitude") or data.get("bottomleft_latitude") or data.get("bottomleft_latitude_refined", -90.0))
            ur_lat = float(data.get("upper_right_latitude") or data.get("topright_latitude") or data.get("topright_latitude_refined", -90.0))
            lr_lat = float(data.get("lower_right_latitude") or data.get("bottomright_latitude") or data.get("bottomright_latitude_refined", -90.0))
            ul_lon = float(data.get("upper_left_longitude") or data.get("topleft_longitude") or data.get("topleft_longitude_refined", 0.0))
            ur_lon = float(data.get("upper_right_longitude") or data.get("topright_longitude") or data.get("topright_longitude_refined", 360.0))
            lr_lon = float(data.get("lower_right_longitude") or data.get("bottomright_longitude") or data.get("bottomright_longitude_refined", 360.0))
            ll_lon = float(data.get("lower_left_longitude") or data.get("bottomleft_longitude") or data.get("bottomleft_longitude_refined", 0.0))

            all_lats = [ul_lat, ll_lat, ur_lat, lr_lat]
            all_lons = [ul_lon, ur_lon, lr_lon, ll_lon]
            self.lat_bounds = [min(all_lats), max(all_lats)]
            self.lon_bounds = [min(all_lons), max(all_lons)]

            # Store individual corners
            self.corners = {
                "upper_left": (ul_lat, ul_lon),
                "upper_right": (ur_lat, ur_lon),
                "lower_right": (lr_lat, lr_lon),
                "lower_left": (ll_lat, ll_lon),
                "UL": (ul_lat, ul_lon),
                "UR": (ur_lat, ur_lon),
                "LR": (lr_lat, lr_lon),
                "LL": (ll_lat, ll_lon),
            }

            # Store Cartesian Easting/Northing meters if available
            ul_en_x = data.get("topleft_longitude_en") or data.get("topleft_longitude_refined_en")
            ul_en_y = data.get("topleft_latitude_en") or data.get("topleft_latitude_refined_en")
            ur_en_x = data.get("topright_longitude_en") or data.get("topright_longitude_refined_en")
            ur_en_y = data.get("topright_latitude_en") or data.get("topright_latitude_refined_en")
            lr_en_x = data.get("bottomright_longitude_en") or data.get("bottomright_longitude_refined_en")
            lr_en_y = data.get("bottomright_latitude_en") or data.get("bottomright_latitude_refined_en")
            ll_en_x = data.get("bottomleft_longitude_en") or data.get("bottomleft_longitude_refined_en")
            ll_en_y = data.get("bottomleft_latitude_en") or data.get("bottomleft_latitude_refined_en")
            if ul_en_x and ul_en_y and ur_en_x and ur_en_y and lr_en_x and lr_en_y and ll_en_x and ll_en_y:
                self.cartesian_corners = {
                    "UL": (float(ul_en_y), float(ul_en_x)),
                    "UR": (float(ur_en_y), float(ur_en_x)),
                    "LR": (float(lr_en_y), float(lr_en_x)),
                    "LL": (float(ll_en_y), float(ll_en_x)),
                }

            # Heading determination:
            if "orbit_limb_direction" in data:
                self.orbit_heading = data["orbit_limb_direction"]
            elif ul_lat < ll_lat:
                self.orbit_heading = "Ascending"  # Line 0 is South, Line N is North
            else:
                self.orbit_heading = "Descending"  # Line 0 is North, Line N is South

            # Sensor detection — check product ID first, then XML filename only.
            # NEVER check full path (parent dirs like "IIRS-OHRC Pair" contain false positives).
            product_id_lower = self.product_id.lower()
            xml_filename_lower = xml_p.name.lower() if xml_p else ""
            sensor_hint = product_id_lower + " " + xml_filename_lower + " " + inst

            if "iir" in product_id_lower or "iirs" in inst or "INFRARED" in inst:
                self.sensor = "IIRS"
                if self.resolution_m == 0:
                    self.resolution_m = float(data.get("pixel_resolution", 69.04))
                self.bands = 256
            elif "ohr" in product_id_lower or "ohrc" in inst or "HIGH RESOLUTION" in inst:
                self.sensor = "OHRC"
                if self.resolution_m == 0:
                    self.resolution_m = float(data.get("pixel_resolution", 0.25))
            elif "tmc" in product_id_lower or "TMC" in inst or "TERRAIN MAPPING" in inst:
                self.sensor = "TMC2"
                if self.resolution_m == 0:
                    self.resolution_m = float(data.get("pixel_resolution", 5.0))
            elif "nac" in product_id_lower or "NAC" in inst or "LRO" in inst:
                self.sensor = "LRO_NAC"
                if self.resolution_m == 0:
                    self.resolution_m = float(data.get("pixel_resolution", 0.5))
            elif "selene" in product_id_lower or "TC" in inst or "SELENE" in inst:
                self.sensor = "SELENE_TC"
                if self.resolution_m == 0:
                    self.resolution_m = float(data.get("pixel_resolution", 10.0))
            # Last resort: check XML filename only (not full path!)
            elif "iir" in xml_filename_lower:
                self.sensor = "IIRS"
                if self.resolution_m == 0:
                    self.resolution_m = float(data.get("pixel_resolution", 69.04))
                self.bands = 256
            elif "ohr" in xml_filename_lower:
                self.sensor = "OHRC"
                if self.resolution_m == 0:
                    self.resolution_m = float(data.get("pixel_resolution", 0.25))
            elif "tmc" in xml_filename_lower:
                self.sensor = "TMC2"
                if self.resolution_m == 0:
                    self.resolution_m = float(data.get("pixel_resolution", 5.0))

        except Exception as e:
            pass

    def _parse_hdr(self, hdr_p: Path):
        try:
            lines = hdr_p.read_text().splitlines()
            for l in lines:
                if "=" in l:
                    k, v = l.split("=", 1)
                    k, v = k.strip().lower(), v.strip()
                    if k == "lines":
                        self.lines = int(v)
                    elif k == "samples":
                        self.samples = int(v)
                    elif k == "bands":
                        self.bands = int(v)
        except Exception:
            pass

    def get_solar_vector(self) -> List[float]:
        az_rad = math.radians(self.sun_azimuth_deg)
        el_rad = math.radians(self.sun_elevation_deg)
        inc_rad = math.radians(self.solar_incidence_deg)
        return [math.sin(az_rad), math.cos(az_rad), math.sin(el_rad), math.cos(inc_rad)]

    def load_raster_north_up(self) -> np.ndarray:
        """Loads and returns calibrated 2D raster oriented North-up."""
        arr = None

        # For IIRS: prefer raw .qub data (has spectral info, correct dimensions)
        # For other sensors: browse PNG is fine for coarse matching
        if self.sensor == "IIRS" and self.raw_data_path and self.raw_data_path.suffix.lower() == ".qub":
            arr = self._load_qub_vnir()
        elif self.raw_data_path and self.raw_data_path.suffix.lower() == ".npy":
            raw_arr = np.load(self.raw_data_path)
            raw_arr = np.nan_to_num(raw_arr, nan=float(np.nanmedian(raw_arr) if not np.isnan(raw_arr).all() else 0.0))
            if raw_arr.dtype != np.uint8:
                p2, p98 = np.percentile(raw_arr, (2, 98))
                norm = np.clip((raw_arr - p2) / max(1e-4, p98 - p2), 0.0, 1.0)
                arr = (norm * 255).astype(np.uint8)
            else:
                arr = raw_arr
        elif self.browse_path and self.browse_path.exists():
            arr = cv2.imread(str(self.browse_path), cv2.IMREAD_GRAYSCALE)
        elif self.raw_data_path and self.raw_data_path.suffix.lower() == ".qub":
            arr = self._load_qub_vnir()
        elif self.raw_data_path and self.raw_data_path.suffix.lower() in [".png", ".tif", ".tiff", ".jpg", ".jpeg"]:
            raw_img = cv2.imread(str(self.raw_data_path), cv2.IMREAD_UNCHANGED)
            if raw_img is None:
                try:
                    from PIL import Image
                    raw_img = np.array(Image.open(str(self.raw_data_path)))
                except Exception:
                    raw_img = None
            if raw_img is not None:
                if raw_img.ndim == 3 and raw_img.shape[-1] in (3, 4):
                    raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
                raw_img = np.nan_to_num(raw_img.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
                if raw_img.dtype != np.uint8:
                    p2, p98 = np.percentile(raw_img, (2, 98))
                    norm = np.clip((raw_img - p2) / max(1e-4, p98 - p2), 0.0, 1.0)
                    arr = (norm * 255).astype(np.uint8)
                else:
                    arr = raw_img

        if arr is not None:
            if self.orbit_heading == "Ascending":
                # Chandrayaan-2 Ascending passes fly South-to-North:
                # Line 0 is South, Line N is North (requires vertical inversion).
                # Sample 0 is East, Sample N is West (requires horizontal inversion).
                # Rotating 180 degrees (cv2.flip(arr, -1)) brings North to Top and East to Right.
                arr = cv2.flip(arr, -1)
        return arr

    def _load_qub_vnir(self) -> np.ndarray:
        """Load IIRS .qub BSQ hyperspectral cube. Synthesize VNIR pseudo-panchromatic."""
        n_lines = self.lines if self.lines > 0 else 2812
        n_samples = self.samples if self.samples > 0 else 250
        n_bands = self.bands if self.bands > 1 else 256
        band_bytes = n_lines * n_samples * 2  # int16
        
        # Read high-SNR VNIR bands (bands 0-14, ~800-1100nm)
        vnir_count = min(15, n_bands)
        bands = []
        try:
            with open(self.raw_data_path, "rb") as f:
                file_size = f.seek(0, 2)
                f.seek(0)
                expected_size = n_bands * band_bytes
                # Verify dimensions match file size
                if file_size < expected_size:
                    # Try to infer correct dimensions from file size
                    total_pixels = file_size // (2 * n_bands)
                    if total_pixels > 0 and n_samples > 0:
                        n_lines = total_pixels // n_samples
                        band_bytes = n_lines * n_samples * 2
                
                for b in range(vnir_count):
                    f.seek(b * band_bytes)
                    raw = f.read(band_bytes)
                    if len(raw) < band_bytes:
                        break
                    buf = np.frombuffer(raw, dtype="<i2").reshape((n_lines, n_samples))
                    bands.append(buf)
        except Exception as e:
            # Fallback to browse PNG if QUB read fails
            if self.browse_path and self.browse_path.exists():
                return cv2.imread(str(self.browse_path), cv2.IMREAD_GRAYSCALE)
            return None

        if not bands:
            if self.browse_path and self.browse_path.exists():
                return cv2.imread(str(self.browse_path), cv2.IMREAD_GRAYSCALE)
            return None
            
        cube = np.stack(bands, axis=0).astype(np.float32)
        pan = np.mean(cube, axis=0)
        p2, p98 = np.percentile(pan, (2, 98))
        norm = np.clip((pan - p2) / max(1e-4, p98 - p2), 0.0, 1.0)
        return (norm * 255).astype(np.uint8)

    def open_raw_memmap(self) -> Optional[np.memmap]:
        """Returns read-only memory-mapped numpy array of raw data (.img or .qub)."""
        if not self.raw_data_path or not self.raw_data_path.exists():
            return None
        if self.lines <= 0 or self.samples <= 0:
            return None

        # Map PDS4 data_type to numpy dtype
        DTYPE_MAP = {
            "unsignedbyte": "u1",
            "signedbyte": "i1",
            "unsignedlsb2": "<u2",
            "signedlsb2": "<i2",
            "unsignedmsb2": ">u2",
            "signedmsb2": ">i2",
            "ieee754lsbsingle": "<f4",
            "ieee754msbsingle": ">f4",
        }
        dt_key = self.data_type.lower()
        np_dt = np.dtype(DTYPE_MAP.get(dt_key, "u1"))

        if self.bands > 1:
            shape = (self.bands, self.lines, self.samples)
        else:
            shape = (self.lines, self.samples)

        try:
            return np.memmap(self.raw_data_path, dtype=np_dt, mode="r", offset=self.offset, shape=shape)
        except Exception:
            return None

    def read_native_window(self, r0: int, c0: int, height: int, width: int, band: int = 0) -> Optional[np.ndarray]:
        """Extracts a 2D native window from raw raster (North-up oriented)."""
        mm = self.open_raw_memmap()
        if mm is None:
            return None

        # If Ascending heading, native row 0 is South, row N-1 is North.
        # Sample 0 is East, Sample N is West.
        if self.orbit_heading == "Ascending":
            nat_r0 = self.lines - (r0 + height)
            nat_c0 = self.samples - (c0 + width)
        else:
            nat_r0 = r0
            nat_c0 = c0

        nat_r0 = max(0, min(self.lines - height, nat_r0))
        nat_c0 = max(0, min(self.samples - width, nat_c0))

        if self.bands > 1:
            tile = np.array(mm[band, nat_r0 : nat_r0 + height, nat_c0 : nat_c0 + width], dtype=np.float32)
        else:
            tile = np.array(mm[nat_r0 : nat_r0 + height, nat_c0 : nat_c0 + width], dtype=np.float32)

        if self.orbit_heading == "Ascending":
            tile = cv2.flip(tile, -1)

        return tile


class UniversalLunarDatasetPair:
    """
    Ingests any arbitrary pair of lunar datasets, automatically discovers files,
    designates the Fixed High-Res Reference Master vs Moving Low-Res Source,
    and prepares them for sub-pixel co-registration <= 0.095m.
    """

    def __init__(self, target_path: Path):
        self.target_path = target_path
        self.product_A: Optional[UniversalLunarProduct] = None
        self.product_B: Optional[UniversalLunarProduct] = None
        self.master_ref: Optional[UniversalLunarProduct] = None  # Higher resolution
        self.moving_src: Optional[UniversalLunarProduct] = None  # Lower resolution
        self.gt_data: Optional[Dict[str, Any]] = None
        
        self._discover_pair()
        self._discover_ground_truth_control_points()

    def _discover_ground_truth_control_points(self):
        """Searches for control_points_gt_*.json in target_path or parent dirs."""
        import json
        gt_candidates = list(self.target_path.glob("control_points_gt_*.json"))
        if not gt_candidates and self.target_path.parent.exists():
            gt_candidates = list(self.target_path.parent.glob("control_points_gt_*.json"))
        if not gt_candidates and self.target_path.parent.parent.exists():
            gt_candidates = list(self.target_path.parent.parent.glob("control_points_gt_*.json"))

        if not gt_candidates:
            return

        gt_path = gt_candidates[0]
        try:
            with open(gt_path) as f:
                data = json.load(f)
            
            pts_list = data.get("annotation", {}).get("control_points", [])
            if not pts_list:
                return

            pts_ref = np.array([[p["ref_x"], p["ref_y"]] for p in pts_list], dtype=np.float32)
            pts_src = np.array([[p["src_x"], p["src_y"]] for p in pts_list], dtype=np.float32)
            
            diag = data.get("diagnostics", {})
            gt_matrix = np.array(diag.get("affine_model_matrix", []), dtype=np.float32) if "affine_model_matrix" in diag else None
            
            self.gt_data = {
                "json_path": str(gt_path),
                "num_control_points": len(pts_list),
                "ref_sensor": data.get("reference_sensor", ""),
                "ref_product_id": data.get("reference_product_id", ""),
                "src_sensor": data.get("source_sensor", ""),
                "src_product_id": data.get("source_product_id", ""),
                "pts_ref": pts_ref,
                "pts_src": pts_src,
                "gt_matrix": gt_matrix,
                "gt_rmse_px": float(diag.get("affine_model_fit_residual_rmse_px", 0.0))
            }
        except Exception:
            self.gt_data = None

    def _discover_pair(self):
        # 1. Check if target_path or its parent has metadata.json
        meta_file = self.target_path / "metadata.json"
        if not meta_file.exists():
            if (self.target_path.parent / "metadata.json").exists():
                meta_file = self.target_path.parent / "metadata.json"
            elif (self.target_path.parent.parent / "metadata.json").exists():
                meta_file = self.target_path.parent.parent / "metadata.json"

        # Check for multi-sensor files in spatial bin format (sensor_*.npy or sensor_*.png)
        sensor_files = [f for f in self.target_path.glob("sensor_*.npy") if "_photometric" not in f.name and "_shadow_mask" not in f.name]
        if not sensor_files:
            sensor_files = [f for f in self.target_path.glob("sensor_*.png") if "_photometric" not in f.name and "_shadow_mask" not in f.name]

        if len(sensor_files) >= 2:
            self._create_from_spatial_bin_files(self.target_path, sensor_files, meta_file)
            return

        has_src = any((self.target_path / f"source{ext}").exists() for ext in ["_ls.npy", ".npy", "_ls.png", ".png", ".jpg", ".tif"])
        has_ref = any((self.target_path / f"reference{ext}").exists() for ext in ["_ls.npy", ".npy", "_ls.png", ".png", ".jpg", ".tif"])

        if has_src and has_ref:
            self._create_from_curated_pair(self.target_path, meta_file)
            return

        # 2. Check if target_path has flat files with _reference and _source suffixes (e.g. SIH dataset)
        refs = sorted(list(self.target_path.glob("*_reference*.tif")) + list(self.target_path.glob("*_reference*.png")))
        srcs = sorted(list(self.target_path.glob("*_source*.tif")) + list(self.target_path.glob("*_source*.png")))
        if refs and srcs:
            self.product_A = UniversalLunarProduct(self.target_path)
            self.product_B = UniversalLunarProduct(self.target_path)
            self.product_A.raw_data_path = refs[0]
            self.product_B.raw_data_path = srcs[0]
            prefix = refs[0].name.split("_reference")[0]
            xml_cand = self.target_path / f"{prefix}.xml"
            if xml_cand.exists():
                self.product_A.xml_path = xml_cand
                self.product_B.xml_path = xml_cand
                self.product_A._parse_xml(xml_cand)
                self.product_B._parse_xml(xml_cand)
            self.master_ref = self.product_A
            self.moving_src = self.product_B
            return

        subdirs = [d for d in self.target_path.iterdir() if d.is_dir()]
        zips = list(self.target_path.glob("*.zip"))
        
        if len(subdirs) >= 2:
            self.product_A = UniversalLunarProduct(subdirs[0])
            self.product_B = UniversalLunarProduct(subdirs[1])
        elif len(zips) >= 2:
            # Staged extraction dir
            stage_dir = Path("MoonX/data/bundle_test")
            stage_dir.mkdir(parents=True, exist_ok=True)
            import zipfile
            for z in zips[:2]:
                with zipfile.ZipFile(z, "r") as zf:
                    for item in zf.namelist():
                        if item.endswith(".xml") or item.endswith(".png") or item.endswith(".csv"):
                            zf.extract(item, stage_dir)
            self.product_A = UniversalLunarProduct(stage_dir)
            self.product_B = UniversalLunarProduct(stage_dir)
        else:
            self.product_A = UniversalLunarProduct(self.target_path)
            self.product_B = self.product_A

        # Automatic Master Role Assignment:
        # The sensor with smaller resolution_m (higher resolution) is the FIXED REFERENCE MASTER!
        if self.product_A.resolution_m <= self.product_B.resolution_m:
            self.master_ref = self.product_A
            self.moving_src = self.product_B
        else:
            self.master_ref = self.product_B
            self.moving_src = self.product_A

    def _create_from_spatial_bin_files(self, scale_dir: Path, sensor_files: List[Path], meta_path: Path):
        import json
        products = []
        meta = {}
        if meta_path and meta_path.exists():
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
            except Exception:
                pass

        scale_name = scale_dir.name  # e.g., "scale_1km"
        
        for sf in sensor_files[:2]:
            prod = UniversalLunarProduct(scale_dir)
            prod.raw_data_path = sf
            # Parse sensor name from filename: sensor_<SENSOR>_<PRODUCT_ID>.npy
            parts = sf.name.replace(".npy", "").replace(".png", "").split("_")
            if len(parts) >= 3:
                if parts[1] == "CH2" and parts[2] == "TMC2":
                    prod.sensor = "CH2_TMC2"
                    prod.product_id = "_".join(parts[3:])
                elif parts[1] == "SELENE" and parts[2] == "TC":
                    prod.sensor = "SELENE_TC"
                    prod.product_id = "_".join(parts[3:])
                else:
                    prod.sensor = parts[1]
                    prod.product_id = "_".join(parts[2:])
            
            # Match with metadata.json if available
            prod_meta = {}
            if "products" in meta:
                for pid, pinfo in meta["products"].items():
                    if pid.lower() in sf.name.lower() or pinfo.get("sensor", "").lower() in sf.name.lower():
                        prod_meta = pinfo
                        prod.product_id = pid
                        if "sensor" in pinfo:
                            prod.sensor = pinfo["sensor"]
                        break
            
            if prod_meta:
                prod.sun_azimuth_deg = float(prod_meta.get("sun_azimuth", 0.0))
                prod.sun_elevation_deg = float(prod_meta.get("sun_elevation", 45.0))
                prod.solar_incidence_deg = float(prod_meta.get("incidence_angle", 90.0 - prod.sun_elevation_deg))
                native_res = float(prod_meta.get("res_m", 1.0))
                
                # Check scale ground width
                if "scales" in prod_meta and scale_name in prod_meta["scales"]:
                    s_info = prod_meta["scales"][scale_name]
                    fp = s_info.get("ground_footprint", {})
                    w_m = float(fp.get("width_m", 1000.0))
                    clat = float(fp.get("center_lat", meta.get("center_lat", -61.62)))
                    clon = float(fp.get("center_lon", meta.get("center_lon", 66.85)))
                    prod.lat_bounds = [clat - 0.01, clat + 0.01]
                    prod.lon_bounds = [clon - 0.01, clon + 0.01]
                    
                    try:
                        arr = np.load(sf) if sf.suffix == ".npy" else cv2.imread(str(sf), 0)
                        if arr is not None and arr.shape[1] > 0:
                            prod.lines = arr.shape[0]
                            prod.samples = arr.shape[1]
                            prod.resolution_m = w_m / float(arr.shape[1])
                        else:
                            prod.resolution_m = native_res
                    except Exception:
                        prod.resolution_m = native_res
                else:
                    prod.resolution_m = native_res
            else:
                try:
                    arr = np.load(sf) if sf.suffix == ".npy" else cv2.imread(str(sf), 0)
                    if arr is not None:
                        prod.lines = arr.shape[0]
                        prod.samples = arr.shape[1]
                        prod.resolution_m = 1000.0 / float(arr.shape[1])
                except Exception:
                    prod.resolution_m = 1.0

            products.append(prod)

        if len(products) >= 2:
            self.product_A = products[0]
            self.product_B = products[1]
            if self.product_A.resolution_m <= self.product_B.resolution_m:
                self.master_ref = self.product_A
                self.moving_src = self.product_B
            else:
                self.master_ref = self.product_B
                self.moving_src = self.product_A

    def _create_from_curated_pair(self, pair_dir: Path, meta_path: Path):
        """Constructs products directly from curated/preprocessed pair folder."""
        import json
        prod_s = UniversalLunarProduct(pair_dir)
        prod_r = UniversalLunarProduct(pair_dir)

        # Assign raw raster paths
        for ext in ["_ls.npy", ".npy", "_ls.png", ".png", ".jpg", ".tif"]:
            if (pair_dir / f"source{ext}").exists():
                prod_s.raw_data_path = pair_dir / f"source{ext}"
                break
        for ext in ["_ls.npy", ".npy", "_ls.png", ".png", ".jpg", ".tif"]:
            if (pair_dir / f"reference{ext}").exists():
                prod_r.raw_data_path = pair_dir / f"reference{ext}"
                break

        if meta_path.exists():
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                prod_s.sensor = meta.get("sensor_source", "SOURCE")
                prod_r.sensor = meta.get("sensor_reference", "REFERENCE")
                prod_s.product_id = meta.get("product_source", pair_dir.name + "_source")
                prod_r.product_id = meta.get("product_reference", pair_dir.name + "_reference")
                prod_s.resolution_m = float(meta.get("source_resolution_m", 5.0))
                prod_r.resolution_m = float(meta.get("reference_resolution_m", 5.0))

                s_az = float(meta.get("source_solar_angles", {}).get("sun_azimuth_deg", 0.0))
                s_el = float(meta.get("source_solar_angles", {}).get("sun_elevation_deg", 45.0))
                s_inc = float(meta.get("source_solar_angles", {}).get("incidence_angle_deg", 90.0 - s_el))
                prod_s.sun_azimuth_deg = s_az
                prod_s.sun_elevation_deg = s_el
                prod_s.solar_incidence_deg = s_inc

                r_az = float(meta.get("reference_solar_angles", {}).get("sun_azimuth_deg", 0.0))
                r_el = float(meta.get("reference_solar_angles", {}).get("sun_elevation_deg", 45.0))
                r_inc = float(meta.get("reference_solar_angles", {}).get("incidence_angle_deg", 90.0 - r_el))
                prod_r.sun_azimuth_deg = r_az
                prod_r.sun_elevation_deg = r_el
                prod_r.solar_incidence_deg = r_inc

                corners = meta.get("tile_geo_corners", {})
                lats = corners.get("lats", [])
                lons = corners.get("lons", [])
                if lats and lons:
                    prod_s.lat_bounds = [min(lats), max(lats)]
                    prod_s.lon_bounds = [min(lons), max(lons)]
                    prod_r.lat_bounds = [min(lats), max(lats)]
                    prod_r.lon_bounds = [min(lons), max(lons)]
                elif "center_lat" in meta and "center_lon" in meta:
                    clat = float(meta["center_lat"])
                    clon = float(meta["center_lon"])
                    prod_s.lat_bounds = [clat - 0.1, clat + 0.1]
                    prod_s.lon_bounds = [clon - 0.1, clon + 0.1]
                    prod_r.lat_bounds = [clat - 0.1, clat + 0.1]
                    prod_r.lon_bounds = [clon - 0.1, clon + 0.1]
            except Exception:
                pass

        self.product_A = prod_s
        self.product_B = prod_r
        # Fixed reference is reference, moving is source
        self.master_ref = prod_r
        self.moving_src = prod_s

    def compute_mutual_ground_overlap(self) -> Dict[str, Any]:
        """Calculates geographic intersection, distance between centroids, and swath containment."""
        mA, mB = self.master_ref, self.moving_src
        lat_min = max(mA.lat_bounds[0], mB.lat_bounds[0])
        lat_max = min(mA.lat_bounds[1], mB.lat_bounds[1])
        lon_min = max(mA.lon_bounds[0], mB.lon_bounds[0])
        lon_max = min(mA.lon_bounds[1], mB.lon_bounds[1])

        overlap_lat = max(0.0, lat_max - lat_min) if lat_max >= lat_min else 0.0
        overlap_lon = max(0.0, lon_max - lon_min) if lon_max >= lon_min else 0.0
        has_overlap = (lat_max > lat_min) and (lon_max > lon_min)

        c_lat_A = 0.5 * (mA.lat_bounds[0] + mA.lat_bounds[1])
        c_lon_A = 0.5 * (mA.lon_bounds[0] + mA.lon_bounds[1])
        c_lat_B = 0.5 * (mB.lat_bounds[0] + mB.lat_bounds[1])
        c_lon_B = 0.5 * (mB.lon_bounds[0] + mB.lon_bounds[1])

        p1, p2 = math.radians(c_lat_A), math.radians(c_lat_B)
        dp, dl = math.radians(c_lat_B - c_lat_A), math.radians(c_lon_B - c_lon_A)
        a = math.sin(dp / 2.0)**2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0)**2
        c = 2.0 * math.atan2(math.sqrt(max(0.0, a)), math.sqrt(max(0.0, 1.0 - a)))
        dist_km = 1737.4 * c

        return {
            "has_overlap": has_overlap,
            "great_circle_distance_km": round(dist_km, 2),
            "mutual_lat_range": [lat_min, lat_max] if has_overlap else [],
            "mutual_lon_range": [lon_min, lon_max] if has_overlap else [],
            "overlap_lat_span_deg": overlap_lat,
            "overlap_lon_span_deg": overlap_lon,
        }
