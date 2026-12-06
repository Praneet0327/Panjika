"""
PyTorch Dataset Loader for X-Factor Curated Lunar Multi-Modal Pairs.
Preserves FULL 512x512 resolution (zero cropping).
Provides 3-Channel Lunar Invariant Representation (Radiance, Lommel-Seeliger, Phase Congruency)
and Solar Ephemeris Telemetry for Train, Validation, and Test splits with zero spatial data leakage.
"""

import os
import json
from pathlib import Path
from typing import Optional, Dict, Any, List, Union, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import cv2

try:
    from core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor
except ImportError:
    from ..core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor


class XFactorDataset(Dataset):
    """
    Dataset loader for Lunar Image Pairs supporting Native Variable Resolutions (e.g., 125x125 vs 50x50,
    400x400 vs 100x100, 400x400 vs 2000x2000) for scale-invariance learning.
    """

    def __init__(
        self,
        base_dir: Optional[str] = None,
        split: str = "train",
        sensor_pair: Optional[str] = None,
        tri_channel: bool = True,
        compute_phase_congruency: bool = False,
        normalize: bool = True,
        target_size: Optional[Tuple[int, int]] = None,
        pad_to_multiple: Optional[int] = 8,
    ):
        """
        Args:
            base_dir: Path to dataset root (e.g. 'X-Factor', or audit sample folder like 't1_regenerated_v9_sample_100').
            split: 'train', 'val', 'test', 'usable', or 'all'.
            sensor_pair: Optional filter, e.g. 'CH2_TMC2 -> CH1_TMC' or 'IIRS -> SELENE_MI'.
            tri_channel: If True, returns 3-channel lunar invariant tensors [3, H, W].
            compute_phase_congruency: If True, computes Phase Congruency for Channel 2.
            normalize: Normalize intensities to [0, 1].
            target_size: If specified (e.g., (512, 512)), resizes images. If None, preserves NATIVE variable resolutions.
            pad_to_multiple: Pads height and width to nearest multiple (default: 8 for 3-level FPN).
        """
        self.split = split.lower()
        self.tri_channel = tri_channel
        self.compute_pc = compute_phase_congruency
        self.normalize = normalize
        self.target_size = target_size
        self.pad_to_multiple = pad_to_multiple

        self.ls_normalizer = LommelSeeligerNormalizer()
        if self.compute_pc:
            self.pc_extractor = PhaseCongruencyExtractor(n_scales=2, n_orientations=3)

        # Auto-locate dataset directory
        if base_dir is None:
            candidates = [
                r"C:\Sources\SIH 2026 Software\audit\dataset_v9_spatial_bins",
                r"C:\Sources\SIH 2026 Software\audit\t1_regenerated_v9_sample_100",
                r"C:\Users\prane\Desktop\Selenographia\X-Factor",
                os.path.join(os.path.dirname(__file__), "..", "..", "X-Factor"),
            ]
            for cand in candidates:
                if os.path.exists(cand):
                    base_dir = os.path.abspath(cand)
                    break

        if base_dir is None or not os.path.exists(base_dir):
            raise FileNotFoundError(f"Could not find valid dataset directory at {base_dir}")

        self.xfactor_dir = base_dir

        # Check if base_dir is Spatial Bins Schema (contains spot_* directories)
        spot_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and d.startswith("spot_")]
        if spot_dirs:
            try:
                from .spatial_bins_dataset import SpatialBinsDataset
            except ImportError:
                from spatial_bins_dataset import SpatialBinsDataset
            self._sb_ds = SpatialBinsDataset(
                base_dir=base_dir,
                split=split,
                sensor_pair=sensor_pair,
                tri_channel=tri_channel,
                compute_phase_congruency=compute_phase_congruency,
                target_size=target_size,
                pad_to_multiple=pad_to_multiple,
            )
            self.df = pd.DataFrame(self._sb_ds.pairs_catalog)
            print(f"[XFactorDataset -> SpatialBinsDataset] Delegated to SpatialBinsDataset ({len(self._sb_ds)} pairs)")
            return

        self._sb_ds = None
        self.pairs_dir = os.path.join(base_dir, "X-factor Curated Lunar Pairs")
        if not os.path.exists(self.pairs_dir):
            self.pairs_dir = base_dir

        # Try catalog CSV vs direct pair directories
        csv_candidates = [
            os.path.join(self.xfactor_dir, "dataset_splits.csv"),
            os.path.join(os.path.dirname(__file__), "splits", "dataset_splits.csv"),
        ]
        catalog_path = next((c for c in csv_candidates if os.path.exists(c)), None)

        # Check if pairs exist directly as subdirectories (e.g., pair_v9_0000, pair_001, etc.)
        direct_pairs = []
        if os.path.exists(self.pairs_dir):
            for d in os.listdir(self.pairs_dir):
                dpath = os.path.join(self.pairs_dir, d)
                if os.path.isdir(dpath) and (
                    os.path.exists(os.path.join(dpath, "source.npy")) or
                    os.path.exists(os.path.join(dpath, "source.png"))
                ):
                    direct_pairs.append(d)

        if direct_pairs:
            # Construct DataFrame dynamically from folder structure
            records = []
            direct_pairs.sort()
            for p in direct_pairs:
                p_path = os.path.join(self.pairs_dir, p)
                meta_file = os.path.join(p_path, "metadata.json")
                meta = {}
                if os.path.exists(meta_file):
                    try:
                        with open(meta_file, "r") as mf:
                            meta = json.load(mf)
                    except Exception:
                        pass
                records.append({
                    "pair_dir": p,
                    "sensor_pair": meta.get("stratum") or meta.get("sensor_pair") or f"{meta.get('sensor_source', 'SRC')} -> {meta.get('sensor_reference', 'REF')}",
                    "scale": meta.get("scale") or "multi-scale",
                    "orig_pair": meta.get("pair_index") or p,
                    "sun_azimuth_source": meta.get("sun_azimuth_source", 90.0),
                    "sun_azimuth_ref": meta.get("sun_azimuth_ref", 90.0),
                    "sun_elevation_source": meta.get("sun_elevation_source", 45.0),
                    "sun_elevation_ref": meta.get("sun_elevation_ref", 45.0),
                    "source_res_m": meta.get("source_res_m", 1.0),
                    "ref_res_m": meta.get("reference_res_m") or meta.get("ref_res_m") or 1.0,
                    "split": self.split,
                    "is_usable": True,
                })
            df = pd.DataFrame(records)
            if sensor_pair is not None:
                df = df[df["sensor_pair"] == sensor_pair]
            self.df = df.reset_index(drop=True)
        elif catalog_path and os.path.exists(catalog_path):
            df = pd.read_csv(catalog_path)
            if self.split in ["train", "val", "test"]:
                df = df[df["split"] == self.split]
            elif self.split == "usable":
                df = df[df["is_usable"] == True]

            if sensor_pair is not None:
                df = df[df["sensor_pair"] == sensor_pair]
            self.df = df.reset_index(drop=True)
        else:
            raise FileNotFoundError(f"Cannot find dataset_splits.csv or direct pair folders in {self.xfactor_dir}")

        print(f"[XFactorDataset] Loaded {len(self.df)} pairs (split='{self.split}', target_size={self.target_size}, pad_multiple={self.pad_to_multiple})")

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, pair_path: str, prefix: str) -> np.ndarray:
        """
        Loads native array for source or reference preserving native resolution.
        """
        npy_path = os.path.join(pair_path, f"{prefix}.npy")
        if os.path.exists(npy_path):
            try:
                arr = np.load(npy_path)
                if not np.all(np.isnan(arr)):
                    arr = np.nan_to_num(arr, nan=float(np.nanmean(arr)))
                    return arr.astype(np.float32)
            except Exception:
                pass

        png_path = os.path.join(pair_path, f"{prefix}.png")
        if os.path.exists(png_path):
            img = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return img.astype(np.float32)

        ls_npy = os.path.join(pair_path, f"{prefix}_ls.npy")
        if os.path.exists(ls_npy):
            try:
                arr = np.load(ls_npy)
                if not np.all(np.isnan(arr)):
                    arr = np.nan_to_num(arr, nan=float(np.nanmean(arr)))
                    return arr.astype(np.float32)
            except Exception:
                pass

        ls_png = os.path.join(pair_path, f"{prefix}_ls.png")
        if os.path.exists(ls_png):
            img = cv2.imread(ls_png, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return img.astype(np.float32)

        raise FileNotFoundError(f"Could not load {prefix} image from {pair_path}")

    def _load_ls_image(self, pair_path: str, prefix: str, raw_arr: np.ndarray) -> np.ndarray:
        ls_npy = os.path.join(pair_path, f"{prefix}_ls.npy")
        if os.path.exists(ls_npy):
            try:
                arr = np.load(ls_npy)
                if not np.all(np.isnan(arr)):
                    arr = np.nan_to_num(arr, nan=float(np.nanmean(arr)))
                    return arr.astype(np.float32)
            except Exception:
                pass

        ls_png = os.path.join(pair_path, f"{prefix}_ls.png")
        if os.path.exists(ls_png):
            img = cv2.imread(ls_png, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return img.astype(np.float32)

        norm_res = self.ls_normalizer(raw_arr)
        if isinstance(norm_res, torch.Tensor):
            norm_res = norm_res.cpu().numpy()
        return norm_res.astype(np.float32)

    def _build_tri_channel(self, raw_arr: np.ndarray, ls_arr: np.ndarray) -> np.ndarray:
        h, w = raw_arr.shape[:2]
        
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
        """
        Pads 2D array (H, W) or 3D array (C, H, W) to nearest multiple of grid size.
        Returns:
          padded_arr: np.ndarray
          padding: (pad_top, pad_left, pad_bottom, pad_right)
        """
        is_3d = (arr.ndim == 3)
        if is_3d:
            c, h, w = arr.shape
        else:
            h, w = arr.shape

        pad_h = (multiple - (h % multiple)) % multiple
        pad_w = (multiple - (w % multiple)) % multiple

        if pad_h == 0 and pad_w == 0:
            return arr, (0, 0, 0, 0)

        pad_top = 0
        pad_left = 0
        pad_bottom = pad_h
        pad_right = pad_w

        if is_3d:
            padded = np.pad(arr, ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)), mode="edge")
        else:
            padded = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="edge")

        return padded, (pad_top, pad_left, pad_bottom, pad_right)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if hasattr(self, "_sb_ds") and self._sb_ds is not None:
            return self._sb_ds[idx]

        row = self.df.iloc[idx]
        pair_dir = row["pair_dir"]
        pair_path = os.path.join(self.pairs_dir, pair_dir)

        # Load native images
        source_raw = self._load_image(pair_path, "source")
        ref_raw = self._load_image(pair_path, "reference")

        orig_src_shape = source_raw.shape[:2]
        orig_ref_shape = ref_raw.shape[:2]

        # Apply forced target_size if explicitly requested, otherwise keep native resolutions
        if self.target_size is not None:
            if source_raw.shape != self.target_size:
                source_raw = cv2.resize(source_raw, (self.target_size[1], self.target_size[0]), interpolation=cv2.INTER_LINEAR)
            if ref_raw.shape != self.target_size:
                ref_raw = cv2.resize(ref_raw, (self.target_size[1], self.target_size[0]), interpolation=cv2.INTER_LINEAR)

        # Load Lommel-Seeliger photometric correction
        source_ls = self._load_ls_image(pair_path, "source", source_raw)
        ref_ls = self._load_ls_image(pair_path, "reference", ref_raw)
        if self.target_size is not None:
            if source_ls.shape != self.target_size:
                source_ls = cv2.resize(source_ls, (self.target_size[1], self.target_size[0]), interpolation=cv2.INTER_LINEAR)
            if ref_ls.shape != self.target_size:
                ref_ls = cv2.resize(ref_ls, (self.target_size[1], self.target_size[0]), interpolation=cv2.INTER_LINEAR)

        # Build feature maps (tri-channel or 1-channel)
        if self.tri_channel:
            source_arr = self._build_tri_channel(source_raw, source_ls)
            ref_arr = self._build_tri_channel(ref_raw, ref_ls)
        else:
            s_norm = (source_raw - source_raw.min()) / (source_raw.max() - source_raw.min() + 1e-6)
            r_norm = (ref_raw - ref_raw.min()) / (ref_raw.max() - ref_raw.min() + 1e-6)
            source_arr = np.expand_dims(s_norm, axis=0)
            ref_arr = np.expand_dims(r_norm, axis=0)

        # Apply pad_to_multiple (e.g. padding to multiples of 8)
        if self.pad_to_multiple is not None and self.pad_to_multiple > 1:
            source_arr, pad_src = self._pad_to_multiple(source_arr, self.pad_to_multiple)
            ref_arr, pad_ref = self._pad_to_multiple(ref_arr, self.pad_to_multiple)
        else:
            pad_src = (0, 0, 0, 0)
            pad_ref = (0, 0, 0, 0)

        source_tensor = torch.from_numpy(source_arr).float()
        ref_tensor = torch.from_numpy(ref_arr).float()

        # Solar Ephemeris & Resolution metadata
        az_s = float(row["sun_azimuth_source"]) if pd.notnull(row.get("sun_azimuth_source")) else 90.0
        az_r = float(row["sun_azimuth_ref"]) if pd.notnull(row.get("sun_azimuth_ref")) else 90.0
        el_s = float(row["sun_elevation_source"]) if pd.notnull(row.get("sun_elevation_source")) else 45.0
        el_r = float(row["sun_elevation_ref"]) if pd.notnull(row.get("sun_elevation_ref")) else 45.0
        
        delta_az_rad = np.radians((az_r - az_s) % 360.0)
        el_s_rad = np.radians(el_s)
        el_r_rad = np.radians(el_r)
        
        ephemeris_vec = torch.tensor([
            np.sin(delta_az_rad),
            np.cos(delta_az_rad),
            np.sin(el_s_rad),
            np.sin(el_r_rad)
        ], dtype=torch.float32)

        res_s = float(row["source_res_m"]) if pd.notnull(row.get("source_res_m")) else 1.0
        res_r = float(row["ref_res_m"]) if pd.notnull(row.get("ref_res_m")) else 1.0
        scale_ratio = res_s / max(1e-6, res_r)

        return {
            "source": source_tensor,               # [3, H_s_pad, W_s_pad]
            "reference": ref_tensor,             # [3, H_r_pad, W_r_pad]
            "ephemeris": ephemeris_vec,           # [4]
            "pair_dir": pair_dir,
            "sensor_pair": str(row.get("sensor_pair", "Unknown")),
            "scale": str(row.get("scale", "1.0")),
            "orig_pair": str(row.get("orig_pair", pair_dir)),
            "source_res_m": res_s,
            "ref_res_m": res_r,
            "scale_ratio": scale_ratio,
            "orig_src_shape": orig_src_shape,    # (H_s, W_s)
            "orig_ref_shape": orig_ref_shape,    # (H_r, W_r)
            "pad_src": pad_src,                  # (top, left, bottom, right)
            "pad_ref": pad_ref,                  # (top, left, bottom, right)
            "source_raw": torch.from_numpy(source_raw).float(),
            "ref_raw": torch.from_numpy(ref_raw).float()
        }


def collate_variable_resolution(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate function for PyTorch DataLoader handling variable-resolution multi-modal image pairs.
    Pads batch tensors to max H and W of the batch while preserving individual metadata.
    """
    if len(batch) == 1:
        item = batch[0]
        return {
            k: v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]
            for k, v in item.items()
        }

    # Find max height and width for source and reference in batch
    max_h_src = max(b["source"].shape[1] for b in batch)
    max_w_src = max(b["source"].shape[2] for b in batch)
    max_h_ref = max(b["reference"].shape[1] for b in batch)
    max_w_ref = max(b["reference"].shape[2] for b in batch)

    # Pad images to max batch dimensions
    padded_sources = []
    padded_refs = []
    ephemerises = []

    for b in batch:
        s = b["source"]
        r = b["reference"]
        
        p_s = F.pad(s, (0, max_w_src - s.shape[2], 0, max_h_src - s.shape[1]))
        p_r = F.pad(r, (0, max_w_ref - r.shape[2], 0, max_h_ref - r.shape[1]))

        padded_sources.append(p_s)
        padded_refs.append(p_r)
        ephemerises.append(b["ephemeris"])

    batch_out = {
        "source": torch.stack(padded_sources, dim=0),
        "reference": torch.stack(padded_refs, dim=0),
        "ephemeris": torch.stack(ephemerises, dim=0),
        "pair_dir": [b["pair_dir"] for b in batch],
        "sensor_pair": [b["sensor_pair"] for b in batch],
        "scale": [b["scale"] for b in batch],
        "orig_pair": [b["orig_pair"] for b in batch],
        "source_res_m": [b["source_res_m"] for b in batch],
        "ref_res_m": [b["ref_res_m"] for b in batch],
        "scale_ratio": [b["scale_ratio"] for b in batch],
        "orig_src_shape": [b["orig_src_shape"] for b in batch],
        "orig_ref_shape": [b["orig_ref_shape"] for b in batch],
        "pad_src": [b["pad_src"] for b in batch],
        "pad_ref": [b["pad_ref"] for b in batch],
        "source_raw": [b["source_raw"] for b in batch],
        "ref_raw": [b["ref_raw"] for b in batch],
    }
    return batch_out
