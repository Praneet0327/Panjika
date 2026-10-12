"""
PyTorch Dataset Loader for Hierarchical Spatial Bins Dataset Schema v9.
Supports multi-sensor pairing across scale bins (scale_1km, scale_2km, scale_5km, scale_10km),
ground truth control points (control_points_gt_*.json), Lommel-Seeliger photometric correction,
shadow masks, and ephemeris conditioning.
"""

import os
import json
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import cv2

try:
    from MoonX.core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor
except ImportError:
    from ..core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor


class SpatialBinsDataset(Dataset):
    """
    Dataset Loader for 'dataset_v9_spatial_bins' schema with multi-scale pairing,
    shadow masks, and ground-truth annotated control points.
    """

    def __init__(
        self,
        base_dir: Optional[str] = None,
        split: str = "train",
        sensor_pair: Optional[str] = None,
        scale_bin: Optional[str] = None,
        tri_channel: bool = True,
        compute_phase_congruency: bool = False,
        target_size: Optional[Tuple[int, int]] = None,
        pad_to_multiple: Optional[int] = 8,
    ):
        """
        Args:
            base_dir: Path to 'dataset_v9_spatial_bins'.
            split: 'train', 'val' / 'validation', 'test', or 'all'.
            sensor_pair: Filter e.g. 'CH2_TMC2 -> LRO_NAC' or 'IIRS -> SELENE_MI'.
            scale_bin: Filter e.g. 'scale_1km', 'scale_2km', 'scale_5km'.
            tri_channel: If True, returns 3-channel lunar invariant tensors [3, H, W].
            compute_phase_congruency: If True, computes Phase Congruency.
            target_size: If specified, resizes images. If None, preserves NATIVE variable resolutions.
            pad_to_multiple: Pads height and width to nearest multiple (default: 8).
        """
        self.split = split.lower()
        if self.split == "val":
            self.split = "validation"

        self.tri_channel = tri_channel
        self.compute_pc = compute_phase_congruency
        self.target_size = target_size
        self.pad_to_multiple = pad_to_multiple

        self.ls_normalizer = LommelSeeligerNormalizer()
        if self.compute_pc:
            self.pc_extractor = PhaseCongruencyExtractor(n_scales=2, n_orientations=3)

        if base_dir is None:
            candidates = [
                r"C:\Sources\SIH 2026 Software\audit\dataset_v9_spatial_bins",
                os.path.join(os.path.dirname(__file__), "..", "..", "audit", "dataset_v9_spatial_bins"),
            ]
            for cand in candidates:
                if os.path.exists(cand):
                    base_dir = os.path.abspath(cand)
                    break

        if base_dir is None or not os.path.exists(base_dir):
            raise FileNotFoundError(f"Could not find dataset_v9_spatial_bins directory at {base_dir}")

        self.root_dir = base_dir
        self.pairs_catalog = self._discover_pairs(sensor_pair_filter=sensor_pair, scale_filter=scale_bin)
        print(f"[SpatialBinsDataset] Loaded {len(self.pairs_catalog)} pair instances for split='{self.split}' (pad_multiple={self.pad_to_multiple})")

    def _discover_pairs(
        self,
        sensor_pair_filter: Optional[str] = None,
        scale_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Scans spot folders, metadata.json, and scale subfolders to construct pair index.
        """
        catalog = []
        spots = sorted([d for d in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, d))])

        for s in spots:
            s_path = os.path.join(self.root_dir, s)
            meta_path = os.path.join(s_path, "metadata.json")
            meta = {}
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r") as mf:
                        meta = json.load(mf)
                except Exception:
                    pass

            spot_split = str(meta.get("dataset_split", "train")).lower()
            if self.split != "all" and spot_split != self.split:
                continue

            products_meta = meta.get("products", {})

            # Load ground truth control points JSONs if available
            gt_dict = {}
            for f in os.listdir(s_path):
                if f.startswith("control_points_gt_") and f.endswith(".json"):
                    try:
                        with open(os.path.join(s_path, f), "r") as gtf:
                            gt_data = json.load(gtf)
                            src_prod = gt_data.get("source_product_id")
                            ref_prod = gt_data.get("reference_product_id")
                            if src_prod and ref_prod:
                                gt_dict[(src_prod, ref_prod)] = gt_data
                                gt_dict[(ref_prod, src_prod)] = gt_data
                    except Exception:
                        pass

            # Discover scale folders inside spot
            scale_folders = [d for d in os.listdir(s_path) if os.path.isdir(os.path.join(s_path, d))]
            if scale_filter:
                scale_folders = [d for d in scale_folders if d == scale_filter]

            for sc in scale_folders:
                sc_path = os.path.join(s_path, sc)
                files = os.listdir(sc_path)

                # Identify product rasters in scale folder
                # Format: sensor_<SENSOR>_<PRODUCT_ID>.npy or .png
                prods_found = {}
                for f in files:
                    if f.endswith(("_photometric.npy", "_shadow_mask.npy")):
                        continue
                    if f.endswith((".npy", ".png")):
                        parts = f.split("_")
                        if len(parts) >= 3 and parts[0] == "sensor":
                            # Reconstruct sensor name and product id
                            # e.g. sensor_CH2_TMC2_ch2_tmc_ncf...
                            # e.g. sensor_LRO_NAC_M1412749438LC...
                            ext_idx = f.rfind(".")
                            stem = f[:ext_idx]
                            # match product ID from products_meta
                            matched_prod_id = None
                            for pid in products_meta.keys():
                                if pid in stem:
                                    matched_prod_id = pid
                                    break
                            if not matched_prod_id:
                                # fallback stem extraction
                                matched_prod_id = stem.replace(f"sensor_{parts[1]}_", "").replace(f"sensor_{parts[1]}_{parts[2]}_", "")

                            if matched_prod_id not in prods_found:
                                prods_found[matched_prod_id] = {
                                    "product_id": matched_prod_id,
                                    "sensor": products_meta.get(matched_prod_id, {}).get("sensor", parts[1]),
                                    "res_m": products_meta.get(matched_prod_id, {}).get("res_m", 1.0),
                                    "sun_azimuth": products_meta.get(matched_prod_id, {}).get("sun_azimuth", 90.0),
                                    "sun_elevation": products_meta.get(matched_prod_id, {}).get("sun_elevation", 45.0),
                                    "stem": stem,
                                    "scale_dir": sc_path,
                                }

                prod_ids = sorted(list(prods_found.keys()))
                # Generate pairwise combinations within scale folder
                for i in range(len(prod_ids)):
                    for j in range(i + 1, len(prod_ids)):
                        pA = prods_found[prod_ids[i]]
                        pB = prods_found[prod_ids[j]]

                        spair_str = f"{pA['sensor']} -> {pB['sensor']}"
                        if sensor_pair_filter and spair_str != sensor_pair_filter:
                            # check reverse filter
                            rev_filter = f"{pB['sensor']} -> {pA['sensor']}"
                            if sensor_pair_filter != rev_filter:
                                continue

                        # Attach GT data if available
                        gt_data = gt_dict.get((pA["product_id"], pB["product_id"])) or gt_dict.get((pB["product_id"], pA["product_id"]))

                        catalog.append({
                            "spot_id": s,
                            "scale": sc,
                            "source_info": pA,
                            "ref_info": pB,
                            "sensor_pair": spair_str,
                            "gt_data": gt_data,
                            "center_lat": meta.get("center_lat", 0.0),
                            "center_lon": meta.get("center_lon", 0.0),
                        })

        return catalog

    def __len__(self) -> int:
        return len(self.pairs_catalog)

    def _load_raster_and_extras(self, info: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Loads raw radiance array, photometrically corrected array, and shadow mask array.
        """
        sc_dir = info["scale_dir"]
        pid = info["product_id"]
        sensor = info["sensor"]

        # Search candidates in scale folder
        raw_arr = None
        for cand in [
            os.path.join(sc_dir, f"sensor_{sensor}_{pid}.npy"),
            os.path.join(sc_dir, f"sensor_{sensor}_{pid}.png"),
        ]:
            if os.path.exists(cand):
                if cand.endswith(".npy"):
                    arr = np.load(cand)
                    np.nan_to_num(arr, copy=False, nan=0.0)
                    raw_arr = arr.astype(np.float32)
                    break
                else:
                    img = cv2.imread(cand, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        raw_arr = img.astype(np.float32)
                        break

        if raw_arr is None:
            # Fallback search any file matching pid in scale folder
            for f in os.listdir(sc_dir):
                if pid in f and not f.endswith(("_photometric.npy", "_shadow_mask.npy")):
                    fpath = os.path.join(sc_dir, f)
                    if f.endswith(".npy"):
                        arr = np.load(fpath)
                        np.nan_to_num(arr, copy=False, nan=0.0)
                        raw_arr = arr.astype(np.float32)
                        break
                    elif f.endswith(".png"):
                        img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
                        if img is not None:
                            raw_arr = img.astype(np.float32)
                            break

        if raw_arr is None:
            raise FileNotFoundError(f"Could not load raw raster for product {pid} in {sc_dir}")

        # Photometric Lommel-Seeliger array
        ls_arr = None
        for cand_ls in [
            os.path.join(sc_dir, f"sensor_{sensor}_{pid}_photometric.npy"),
        ]:
            if os.path.exists(cand_ls):
                try:
                    arr = np.load(cand_ls)
                    np.nan_to_num(arr, copy=False, nan=0.0)
                    ls_arr = arr.astype(np.float32)
                    break
                except Exception:
                    pass

        if ls_arr is None:
            norm_res = self.ls_normalizer(raw_arr)
            if isinstance(norm_res, torch.Tensor):
                norm_res = norm_res.cpu().numpy()
            ls_arr = norm_res.astype(np.float32)

        # Shadow mask array
        shadow_arr = None
        for cand_sh in [
            os.path.join(sc_dir, f"sensor_{sensor}_{pid}_shadow_mask.npy"),
        ]:
            if os.path.exists(cand_sh):
                try:
                    shadow_arr = np.load(cand_sh).astype(np.float32)
                    break
                except Exception:
                    pass

        if shadow_arr is None:
            shadow_arr = np.zeros_like(raw_arr, dtype=np.float32)

        return raw_arr, ls_arr, shadow_arr

    def _build_tri_channel(self, raw_arr: np.ndarray, ls_arr: np.ndarray) -> np.ndarray:
        s0 = raw_arr - raw_arr.min()
        denom0 = raw_arr.max() - raw_arr.min()
        c0 = s0 / (denom0 + 1e-6)

        s1 = ls_arr - ls_arr.min()
        denom1 = ls_arr.max() - ls_arr.min()
        c1 = s1 / (denom1 + 1e-6)

        if self.compute_pc:
            c2 = self.pc_extractor.compute(c0)
        else:
            gx = cv2.Sobel(c0, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(c0, cv2.CV_32F, 0, 1, ksize=3)
            c2 = np.sqrt(gx**2 + gy**2)
            denom2 = c2.max() - c2.min()
            c2 = (c2 - c2.min()) / (denom2 + 1e-6)

        return np.stack([c0, c1, c2], axis=0).astype(np.float32)

    def _pad_to_multiple(self, arr: np.ndarray, multiple: int = 8) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        is_3d = (arr.ndim == 3)
        h, w = arr.shape[1:] if is_3d else arr.shape

        pad_h = (multiple - (h % multiple)) % multiple
        pad_w = (multiple - (w % multiple)) % multiple

        if pad_h == 0 and pad_w == 0:
            return arr, (0, 0, 0, 0)

        pad_top, pad_left = 0, 0
        pad_bottom, pad_right = pad_h, pad_w

        if is_3d:
            padded = np.pad(arr, ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)), mode="edge")
        else:
            padded = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="edge")

        return padded, (pad_top, pad_left, pad_bottom, pad_right)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.pairs_catalog[idx]
        src_info = item["source_info"]
        ref_info = item["ref_info"]

        src_raw, src_ls, src_shadow = self._load_raster_and_extras(src_info)
        ref_raw, ref_ls, ref_shadow = self._load_raster_and_extras(ref_info)

        orig_src_shape = src_raw.shape[:2]
        orig_ref_shape = ref_raw.shape[:2]

        if self.target_size is not None:
            src_raw = cv2.resize(src_raw, (self.target_size[1], self.target_size[0]), interpolation=cv2.INTER_LINEAR)
            ref_raw = cv2.resize(ref_raw, (self.target_size[1], self.target_size[0]), interpolation=cv2.INTER_LINEAR)
            src_ls = cv2.resize(src_ls, (self.target_size[1], self.target_size[0]), interpolation=cv2.INTER_LINEAR)
            ref_ls = cv2.resize(ref_ls, (self.target_size[1], self.target_size[0]), interpolation=cv2.INTER_LINEAR)
            src_shadow = cv2.resize(src_shadow, (self.target_size[1], self.target_size[0]), interpolation=cv2.INTER_NEAREST)
            ref_shadow = cv2.resize(ref_shadow, (self.target_size[1], self.target_size[0]), interpolation=cv2.INTER_NEAREST)

        # Build feature tensors
        if self.tri_channel:
            source_arr = self._build_tri_channel(src_raw, src_ls)
            ref_arr = self._build_tri_channel(ref_raw, ref_ls)
        else:
            s_norm = (src_raw - src_raw.min()) / (src_raw.max() - src_raw.min() + 1e-6)
            r_norm = (ref_raw - ref_raw.min()) / (ref_raw.max() - ref_raw.min() + 1e-6)
            source_arr = np.expand_dims(s_norm, axis=0)
            ref_arr = np.expand_dims(r_norm, axis=0)

        # Apply pad_to_multiple
        if self.pad_to_multiple is not None and self.pad_to_multiple > 1:
            source_arr, pad_src = self._pad_to_multiple(source_arr, self.pad_to_multiple)
            ref_arr, pad_ref = self._pad_to_multiple(ref_arr, self.pad_to_multiple)
            src_shadow_pad, _ = self._pad_to_multiple(src_shadow, self.pad_to_multiple)
            ref_shadow_pad, _ = self._pad_to_multiple(ref_shadow, self.pad_to_multiple)
        else:
            pad_src = (0, 0, 0, 0)
            pad_ref = (0, 0, 0, 0)
            src_shadow_pad = src_shadow
            ref_shadow_pad = ref_shadow

        source_tensor = torch.from_numpy(source_arr).float()
        ref_tensor = torch.from_numpy(ref_arr).float()

        # Solar ephemeris vector
        az_s = float(src_info.get("sun_azimuth", 90.0))
        az_r = float(ref_info.get("sun_azimuth", 90.0))
        el_s = float(src_info.get("sun_elevation", 45.0))
        el_r = float(ref_info.get("sun_elevation", 45.0))

        delta_az_rad = np.radians((az_r - az_s) % 360.0)
        ephemeris_vec = torch.tensor([
            np.sin(delta_az_rad),
            np.cos(delta_az_rad),
            np.sin(np.radians(el_s)),
            np.sin(np.radians(el_r))
        ], dtype=torch.float32)

        res_s = float(src_info.get("res_m", 1.0))
        res_r = float(ref_info.get("res_m", 1.0))
        scale_ratio = res_s / max(1e-6, res_r)

        # Ground truth control points handling
        gt_data = item.get("gt_data")
        gt_pts_src = []
        gt_pts_ref = []
        gt_affine = np.eye(2, 3, dtype=np.float32)

        if gt_data:
            annot = gt_data.get("annotation", {})
            for pt in annot.get("control_points", []):
                gt_pts_src.append([float(pt.get("src_x", 0)), float(pt.get("src_y", 0))])
                gt_pts_ref.append([float(pt.get("ref_x", 0)), float(pt.get("ref_y", 0))])
            aff = gt_data.get("diagnostics", {}).get("affine_model_matrix")
            if aff and len(aff) == 2:
                gt_affine = np.array(aff, dtype=np.float32)

        gt_src_tensor = torch.tensor(gt_pts_src, dtype=torch.float32) if gt_pts_src else torch.zeros((0, 2), dtype=torch.float32)
        gt_ref_tensor = torch.tensor(gt_pts_ref, dtype=torch.float32) if gt_pts_ref else torch.zeros((0, 2), dtype=torch.float32)
        gt_affine_tensor = torch.from_numpy(gt_affine).float()

        return {
            "source": source_tensor,
            "reference": ref_tensor,
            "ephemeris": ephemeris_vec,
            "source_shadow_mask": torch.from_numpy(src_shadow_pad).float(),
            "ref_shadow_mask": torch.from_numpy(ref_shadow_pad).float(),
            "gt_pts_src": gt_src_tensor,
            "gt_pts_ref": gt_ref_tensor,
            "gt_affine": gt_affine_tensor,
            "has_gt": len(gt_pts_src) > 0,
            "spot_id": item["spot_id"],
            "pair_dir": f"{item['spot_id']}_{item['scale']}",
            "sensor_pair": item["sensor_pair"],
            "scale": item["scale"],
            "source_res_m": res_s,
            "ref_res_m": res_r,
            "scale_ratio": scale_ratio,
            "orig_src_shape": orig_src_shape,
            "orig_ref_shape": orig_ref_shape,
            "pad_src": pad_src,
            "pad_ref": pad_ref,
            "source_raw": torch.from_numpy(src_raw).float(),
            "ref_raw": torch.from_numpy(ref_raw).float(),
        }
