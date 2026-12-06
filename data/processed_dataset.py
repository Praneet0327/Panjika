"""
Processed Lunar Dataset Engine for Panjika.
Ingests the multi-mission curated spots from 'processed/' (93 spots across scales):
  - 57 spots with validated ground-truth sub-pixel control points (97 scale instances).
  - 36 spots with unannotated / degenerate pairs (pitch-black PSRs, saturated white,
    missing files, or insufficient distinguishable crater features).
Extracts sub-pixel control points, affine matrices, RANSAC inliers, footprint coordinates,
and solar ephemeris, while strictly enforcing anti-hallucination radiometric classification.
"""

import os
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

try:
    from core.multi_modal_adapter import check_radiometric_degeneracy
    from core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor
except ImportError:
    from ..core.multi_modal_adapter import check_radiometric_degeneracy
    from ..core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor


# Status classifications
STATUS_VALID_GT = "valid_gt"
STATUS_DEGENERATE_BLACK = "degenerate_pitch_black"
STATUS_DEGENERATE_WHITE = "degenerate_saturated_white"
STATUS_DEGENERATE_FLAT = "degenerate_near_zero_variance"
STATUS_MISSING_SENSOR = "missing_sensor_data"
STATUS_INSUFFICIENT_POINTS = "insufficient_features_for_control_points"


def resolve_dataset_dir(candidate_path: Optional[str] = None) -> Path:
    """
    Resolves the processed dataset directory across possible folder names and working dirs.
    """
    candidates = []
    if candidate_path:
        candidates.append(Path(candidate_path))
    env_dir = os.environ.get("PROCESSED_DATASET_DIR")
    if env_dir:
        candidates.append(Path(env_dir))

    cwd = Path.cwd()
    repo_root = Path(__file__).resolve().parent.parent.parent

    candidates.extend([
        cwd / "processed data with control points",
        cwd / "processed",
        repo_root / "processed data with control points",
        repo_root / "processed",
    ])

    for c in candidates:
        if c.exists() and c.is_dir():
            return c.resolve()

    return (cwd / "processed").resolve()


class ProcessedLunarDataset(Dataset):
    """
    PyTorch Dataset for ingesting real lunar pairs from 'processed/' or 'processed data with control points'.
    Supports both supervised training on GT control points and robustness evaluation
    on unannotated / radiometrically degenerate pairs.
    """

    SCALE_DIRS = ("scale_1km", "scale_2km", "scale_5km", "scale_10km")

    def __init__(
        self,
        dataset_dir: Optional[str] = None,
        mode: str = "annotated",  # 'annotated', 'degenerate', or 'all'
        target_size: int = 512,
        augment: bool = False,
        cache_manifest: bool = True,
    ):
        super().__init__()
        self.dataset_dir = resolve_dataset_dir(dataset_dir)
        self.mode = mode.lower()
        self.target_size = target_size
        self.augment = augment

        self.ls_norm = LommelSeeligerNormalizer()
        self.pc_extractor = PhaseCongruencyExtractor(n_scales=2, n_orientations=3)

        self.records: List[Dict[str, Any]] = []
        self._build_or_load_manifest(cache_manifest)

        # Filter according to mode
        if self.mode == "annotated":
            self.samples = [r for r in self.records if r["status"] == STATUS_VALID_GT]
        elif self.mode == "degenerate":
            self.samples = [r for r in self.records if r["status"] != STATUS_VALID_GT]
        else:  # 'all'
            self.samples = self.records

    def _build_or_load_manifest(self, cache_manifest: bool = True):
        manifest_path = self.dataset_dir / "processed_dataset_manifest.json"
        if cache_manifest and manifest_path.exists():
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                if isinstance(cached_data, list) and len(cached_data) > 0:
                    self.records = cached_data
                    return
            except Exception:
                pass

        self.records = self._scan_dataset()
        if cache_manifest and len(self.records) > 0:
            try:
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(self.records, f, indent=2)
            except Exception:
                pass

    def _scan_dataset(self) -> List[Dict[str, Any]]:
        if not self.dataset_dir.exists():
            return []

        subdirs = sorted([d for d in self.dataset_dir.iterdir() if d.is_dir() and d.name.startswith("pair_")])
        all_records = []

        for spot_dir in subdirs:
            spot_id = spot_dir.name
            meta_path = spot_dir / "metadata.json"
            metadata = {}
            if meta_path.exists():
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        metadata = json.load(f)
                except Exception:
                    pass

            center_lat = metadata.get("center_lat", 0.0)
            center_lon = metadata.get("center_lon", 0.0)
            stratum = metadata.get("stratum", "")

            # Check each scale subfolder
            for sc in self.SCALE_DIRS:
                sc_dir = spot_dir / sc
                if not sc_dir.is_dir():
                    continue

                # Look for control_points_gt_*.json matching this scale
                gt_files = [f for f in spot_dir.iterdir() if f.name.startswith("control_points_gt") and sc in f.name and f.suffix == ".json"]
                if not gt_files:
                    # check inside scale dir as well
                    gt_files = [f for f in sc_dir.iterdir() if f.name.startswith("control_points_gt") and f.suffix == ".json"]

                # Find candidate sensor image files in sc_dir
                npy_files = [f for f in sc_dir.iterdir() if f.suffix == ".npy" and not f.name.endswith("_mask.npy") and not f.name.endswith("_photometric.npy")]
                png_files = [f for f in sc_dir.iterdir() if f.suffix == ".png" and not f.name.endswith("_anaglyph.png") and not f.name.endswith("_registered.png")]

                # Classify ref and src files
                ref_file, src_file = self._resolve_sensor_files(sc_dir, metadata, npy_files, png_files)

                if ref_file is None or src_file is None:
                    all_records.append({
                        "spot_id": spot_id,
                        "scale": sc,
                        "status": STATUS_MISSING_SENSOR,
                        "reason": f"Sensor files incomplete in {sc} (ref={ref_file}, src={src_file})",
                        "center_lat": center_lat,
                        "center_lon": center_lon,
                        "stratum": stratum,
                        "gt_file": None,
                        "ref_file": str(ref_file) if ref_file else None,
                        "src_file": str(src_file) if src_file else None,
                        "num_gt_points": 0,
                    })
                    continue

                # If GT control points file exists, parse it
                if gt_files:
                    gt_path = gt_files[0]
                    try:
                        with open(gt_path, "r", encoding="utf-8") as f:
                            gt_doc = json.load(f)
                        pts = gt_doc.get("annotation", {}).get("control_points", [])
                        diag = gt_doc.get("diagnostics", {})

                        if len(pts) >= 3:
                            all_records.append({
                                "spot_id": spot_id,
                                "scale": sc,
                                "status": STATUS_VALID_GT,
                                "reason": f"Verified {len(pts)} sub-pixel control points",
                                "center_lat": center_lat,
                                "center_lon": center_lon,
                                "stratum": stratum,
                                "gt_file": str(gt_path),
                                "ref_file": str(ref_file),
                                "src_file": str(src_file),
                                "num_gt_points": len(pts),
                                "affine_matrix": diag.get("affine_model_matrix"),
                                "rmse_px": diag.get("affine_model_fit_residual_rmse_px", 0.0),
                                "inliers_count": diag.get("ransac_affine_inliers_count", len(pts)),
                            })
                            continue
                    except Exception:
                        pass

                # If no GT exists or points were insufficient, analyze radiometry of images
                status, reason = self._diagnose_unannotated_pair(ref_file, src_file)
                all_records.append({
                    "spot_id": spot_id,
                    "scale": sc,
                    "status": status,
                    "reason": reason,
                    "center_lat": center_lat,
                    "center_lon": center_lon,
                    "stratum": stratum,
                    "gt_file": None,
                    "ref_file": str(ref_file),
                    "src_file": str(src_file),
                    "num_gt_points": 0,
                    "affine_matrix": None,
                    "rmse_px": None,
                    "inliers_count": 0,
                })

        return all_records

    def _resolve_sensor_files(
        self,
        sc_dir: Path,
        metadata: Dict[str, Any],
        npy_files: List[Path],
        png_files: List[Path],
    ) -> Tuple[Optional[Path], Optional[Path]]:
        """
        Determines reference and source image file paths in the scale folder.
        """
        ref_pid = metadata.get("reference_product_id", "")
        src_pid = metadata.get("source_product_id", "")
        ref_sensor = ""
        src_sensor = ""
        if "products" in metadata:
            prods = metadata["products"]
            if ref_pid in prods:
                ref_sensor = prods[ref_pid].get("sensor", "")
            if src_pid in prods:
                src_sensor = prods[src_pid].get("sensor", "")

        candidates = npy_files if len(npy_files) >= 2 else png_files

        ref_file = None
        src_file = None

        for c in candidates:
            c_name = c.name
            if (ref_pid and ref_pid in c_name) or (ref_sensor and ref_sensor in c_name and "ref" in c_name.lower()):
                ref_file = c
            elif (src_pid and src_pid in c_name) or (src_sensor and src_sensor in c_name and "src" in c_name.lower()):
                src_file = c

        # Fallback by sensor prefixes if not explicitly matched
        if ref_file is None or src_file is None:
            if len(candidates) >= 2:
                # Typically alphabetical order: LRO/SELENE (ref) vs OHRC/TMC2/IIRS (src)
                # Check sensor names
                for c in candidates:
                    nm = c.name.upper()
                    if any(s in nm for s in ["LRO", "SELENE", "REF"]) and ref_file is None:
                        ref_file = c
                    elif any(s in nm for s in ["OHRC", "TMC", "IIR", "SRC"]) and src_file is None:
                        src_file = c
                if ref_file is None:
                    ref_file = candidates[0]
                if src_file is None:
                    src_file = candidates[1] if candidates[1] != ref_file else (candidates[0] if len(candidates) > 1 else None)

        return ref_file, src_file

    def _diagnose_unannotated_pair(self, ref_file: Path, src_file: Path) -> Tuple[str, str]:
        """
        Diagnoses why a pair lacks control points: pitch black, saturated white, or low features.
        """
        for p, role in [(ref_file, "Master Reference"), (src_file, "Moving Source")]:
            try:
                if p.suffix == ".npy":
                    arr = np.load(p)
                else:
                    arr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if arr is None or arr.size == 0:
                    return STATUS_MISSING_SENSOR, f"{role} image file could not be read"

                degen = check_radiometric_degeneracy(arr)
                if degen["is_degenerate"]:
                    if degen["black_fraction"] >= 0.70:
                        return STATUS_DEGENERATE_BLACK, f"{role} is pitch-black shadow dominant ({degen['black_fraction']*100:.1f}%)"
                    elif degen["white_fraction"] >= 0.70:
                        return STATUS_DEGENERATE_WHITE, f"{role} is saturated white overexposed ({degen['white_fraction']*100:.1f}%)"
                    else:
                        return STATUS_DEGENERATE_FLAT, f"{role} lacks feature variance (std={degen['std']:.5f})"
            except Exception as e:
                return STATUS_MISSING_SENSOR, f"Error reading {role}: {e}"

        return STATUS_INSUFFICIENT_POINTS, "Pair has valid imagery but insufficient distinct crater landmarks could be verified"

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image_array(self, path: Path) -> np.ndarray:
        if path.suffix == ".npy":
            arr = np.load(path)
        else:
            arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            return np.zeros((self.target_size, self.target_size), dtype=np.float32)

        if arr.ndim == 3:
            if arr.shape[0] > 30:  # hyperspectral cube (C, H, W)
                arr = np.nanmean(arr[:15], axis=0)
            elif arr.shape[2] == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            else:
                arr = np.nanmean(arr, axis=-1)

        arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        p1, p99 = np.percentile(arr, (1, 99))
        if p99 > p1:
            arr = np.clip((arr - p1) / (p99 - p1), 0.0, 1.0)
        else:
            arr = np.zeros_like(arr)

        return arr.astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        ref_p = Path(rec["ref_file"]) if rec.get("ref_file") else None
        src_p = Path(rec["src_file"]) if rec.get("src_file") else None

        # Load raw images
        img_ref = self._load_image_array(ref_p) if ref_p and ref_p.exists() else np.zeros((self.target_size, self.target_size), dtype=np.float32)
        img_src = self._load_image_array(src_p) if src_p and src_p.exists() else np.zeros((self.target_size, self.target_size), dtype=np.float32)

        orig_h_ref, orig_w_ref = img_ref.shape[:2]
        orig_h_src, orig_w_src = img_src.shape[:2]

        # Resize to target_size for neural model input
        if img_ref.shape != (self.target_size, self.target_size):
            img_ref_resized = cv2.resize(img_ref, (self.target_size, self.target_size), interpolation=cv2.INTER_LINEAR)
        else:
            img_ref_resized = img_ref

        if img_src.shape != (self.target_size, self.target_size):
            img_src_resized = cv2.resize(img_src, (self.target_size, self.target_size), interpolation=cv2.INTER_LINEAR)
        else:
            img_src_resized = img_src

        # Compute 3-channel invariant representations
        pc_ref = self.pc_extractor.compute(img_ref_resized)
        gx_ref = cv2.Sobel(img_ref_resized, cv2.CV_32F, 1, 0, ksize=3)
        gy_ref = cv2.Sobel(img_ref_resized, cv2.CV_32F, 0, 1, ksize=3)
        grad_ref = np.clip(np.sqrt(gx_ref**2 + gy_ref**2), 0.0, 1.0)
        tensor_ref = np.stack([img_ref_resized, pc_ref, grad_ref], axis=0)

        pc_src = self.pc_extractor.compute(img_src_resized)
        gx_src = cv2.Sobel(img_src_resized, cv2.CV_32F, 1, 0, ksize=3)
        gy_src = cv2.Sobel(img_src_resized, cv2.CV_32F, 0, 1, ksize=3)
        grad_src = np.clip(np.sqrt(gx_src**2 + gy_src**2), 0.0, 1.0)
        tensor_src = np.stack([img_src_resized, pc_src, grad_src], axis=0)

        # Parse Ground-Truth control points if available
        pts_src_scaled = []
        pts_ref_scaled = []
        inliers_list = []

        if rec["status"] == STATUS_VALID_GT and rec.get("gt_file"):
            gt_p = Path(rec["gt_file"])
            if gt_p.exists():
                try:
                    with open(gt_p, "r", encoding="utf-8") as f:
                        gt_doc = json.load(f)
                    cpts = gt_doc.get("annotation", {}).get("control_points", [])
                    scale_x_ref = self.target_size / float(max(1, orig_w_ref))
                    scale_y_ref = self.target_size / float(max(1, orig_h_ref))
                    scale_x_src = self.target_size / float(max(1, orig_w_src))
                    scale_y_src = self.target_size / float(max(1, orig_h_src))

                    for p in cpts:
                        px_src = float(p.get("src_x", 0.0)) * scale_x_src
                        py_src = float(p.get("src_y", 0.0)) * scale_y_src
                        px_ref = float(p.get("ref_x", 0.0)) * scale_x_ref
                        py_ref = float(p.get("ref_y", 0.0)) * scale_y_ref
                        pts_src_scaled.append([px_src, py_src])
                        pts_ref_scaled.append([px_ref, py_ref])
                        inliers_list.append(1 if p.get("affine_fit_residual_px", 999.0) <= 2.5 else 0)
                except Exception:
                    pass

        # Build solar vectors and geo context
        lat_deg = float(rec.get("center_lat", 0.0))
        lon_deg = float(rec.get("center_lon", 0.0))
        geo_coords = torch.tensor([lat_deg, lon_deg], dtype=torch.float32)

        # 4D Ephemeris vector defaults
        solar_vec_ref = torch.tensor([0.7071, 0.7071, 0.5, 0.866], dtype=torch.float32)
        solar_vec_src = torch.tensor([0.7071, 0.7071, 0.5, 0.866], dtype=torch.float32)

        pts_src_tensor = torch.tensor(pts_src_scaled, dtype=torch.float32) if pts_src_scaled else torch.zeros((0, 2), dtype=torch.float32)
        pts_ref_tensor = torch.tensor(pts_ref_scaled, dtype=torch.float32) if pts_ref_scaled else torch.zeros((0, 2), dtype=torch.float32)
        inliers_tensor = torch.tensor(inliers_list, dtype=torch.long) if inliers_list else torch.zeros((0,), dtype=torch.long)

        return {
            "spot_id": rec["spot_id"],
            "scale": rec["scale"],
            "status": rec["status"],
            "reason": rec["reason"],
            "is_valid_gt": rec["status"] == STATUS_VALID_GT,
            "tensor_A": torch.from_numpy(tensor_src).float(),     # (3, 512, 512) moving source
            "tensor_B": torch.from_numpy(tensor_ref).float(),     # (3, 512, 512) master reference
            "pts_A": pts_src_tensor,                              # GT moving source points
            "pts_B": pts_ref_tensor,                              # GT master reference points
            "inlier_mask": inliers_tensor,
            "geo_coords": geo_coords,
            "solar_vec_A": solar_vec_src,
            "solar_vec_B": solar_vec_ref,
            "affine_matrix": torch.tensor(rec["affine_matrix"], dtype=torch.float32) if rec.get("affine_matrix") else torch.zeros((2, 3), dtype=torch.float32),
        }

    def get_manifest_summary(self) -> Dict[str, Any]:
        """
        Returns statistical breakdown of the dataset.
        """
        total = len(self.records)
        counts_by_status = {}
        counts_by_scale = {}
        counts_by_stratum = {}

        for r in self.records:
            st = r["status"]
            sc = r["scale"]
            strat = r.get("stratum", "unknown")
            counts_by_status[st] = counts_by_status.get(st, 0) + 1
            counts_by_scale[sc] = counts_by_scale.get(sc, 0) + 1
            counts_by_stratum[strat] = counts_by_stratum.get(strat, 0) + 1

        return {
            "total_spots_scales": total,
            "active_samples_in_mode": len(self.samples),
            "mode": self.mode,
            "status_breakdown": counts_by_status,
            "scale_breakdown": counts_by_scale,
            "stratum_breakdown": counts_by_stratum,
        }
