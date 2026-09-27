"""
PyTorch Dataset Loader for X-Factor Curated Lunar Multi-Modal Pairs.
Preserves FULL 512x512 resolution (zero cropping).
Provides 3-Channel Lunar Invariant Representation (Radiance, Lommel-Seeliger, Phase Congruency)
and Solar Ephemeris Telemetry for Train, Validation, and Test splits with zero spatial data leakage.
"""

import os
import json
from pathlib import Path
from typing import Optional, Dict, Any, List, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import cv2

from ..core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor


class XFactorDataset(Dataset):
    """
    Dataset loader for X-Factor Curated Lunar Image Pairs at full 512x512 resolution.
    """

    def __init__(
        self,
        base_dir: Optional[str] = None,
        split: str = "train",
        sensor_pair: Optional[str] = None,
        tri_channel: bool = True,
        compute_phase_congruency: bool = False,
        normalize: bool = True,
    ):
        """
        Args:
            base_dir: Path to 'X-Factor Curated Lunar Pairs' or 'X-Factor' root.
            split: 'train', 'val', 'test', 'usable', or 'all'.
            sensor_pair: Optional filter, e.g. 'CH2_TMC2 -> CH1_TMC' or 'IIRS -> SELENE_MI'.
            tri_channel: If True, returns 3-channel lunar invariant tensors [3, 512, 512].
            compute_phase_congruency: If True, computes Phase Congruency for Channel 2.
            normalize: Normalize intensities to [0, 1].
        """
        self.split = split.lower()
        self.tri_channel = tri_channel
        self.compute_pc = compute_phase_congruency
        self.normalize = normalize
        self.ls_normalizer = LommelSeeligerNormalizer()
        if self.compute_pc:
            self.pc_extractor = PhaseCongruencyExtractor(n_scales=2, n_orientations=3)

        # Auto-locate X-Factor directory
        if base_dir is None:
            candidates = [
                r"C:\Users\prane\Desktop\Selenographia\X-Factor",
                os.path.join(os.path.dirname(__file__), "..", "..", "X-Factor"),
            ]
            for cand in candidates:
                if os.path.exists(cand):
                    base_dir = os.path.abspath(cand)
                    break

        if base_dir is None or not os.path.exists(base_dir):
            raise FileNotFoundError(f"Could not find X-Factor directory at {base_dir}")

        self.xfactor_dir = base_dir
        self.pairs_dir = os.path.join(base_dir, "X-factor Curated Lunar Pairs")
        if not os.path.exists(self.pairs_dir):
            self.pairs_dir = base_dir

        # Load master split catalog
        csv_candidates = [
            os.path.join(self.xfactor_dir, "dataset_splits.csv"),
            os.path.join(os.path.dirname(__file__), "splits", "dataset_splits.csv"),
        ]
        catalog_path = None
        for cand in csv_candidates:
            if os.path.exists(cand):
                catalog_path = cand
                break

        if catalog_path is None or not os.path.exists(catalog_path):
            raise FileNotFoundError(f"Cannot find dataset_splits.csv in {csv_candidates}")

        df = pd.read_csv(catalog_path)

        # Filter by split
        if self.split in ["train", "val", "test"]:
            df = df[df["split"] == self.split]
        elif self.split == "usable":
            df = df[df["is_usable"] == True]

        # Filter by sensor_pair
        if sensor_pair is not None:
            df = df[df["sensor_pair"] == sensor_pair]

        self.df = df.reset_index(drop=True)
        print(f"[XFactorDataset] Loaded {len(self.df)} full 512x512 pairs for split='{self.split}' (sensor_pair={sensor_pair})")

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, pair_path: str, prefix: str) -> np.ndarray:
        """
        Loads native array for source or reference (strictly 512x512), preferring .npy over .png.
        """
        # Native .npy
        npy_path = os.path.join(pair_path, f"{prefix}.npy")
        if os.path.exists(npy_path):
            try:
                arr = np.load(npy_path)
                if not np.all(np.isnan(arr)):
                    arr = np.nan_to_num(arr, nan=float(np.nanmean(arr)))
                    return arr.astype(np.float32)
            except Exception:
                pass

        # Native .png
        png_path = os.path.join(pair_path, f"{prefix}.png")
        if os.path.exists(png_path):
            img = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return img.astype(np.float32)

        # Lommel-Seeliger fallback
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
        """
        Loads pre-computed Lommel-Seeliger image or computes photometric normalization.
        """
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

        # Fallback to analytical Lommel-Seeliger normalizer
        norm_res = self.ls_normalizer(raw_arr)
        if isinstance(norm_res, torch.Tensor):
            norm_res = norm_res.cpu().numpy()
        return norm_res.astype(np.float32)

    def _build_tri_channel(self, raw_arr: np.ndarray, ls_arr: np.ndarray) -> np.ndarray:
        """
        Constructs [3, H, W] lunar-invariant tensor:
          Channel 0: Normalized Radiance
          Channel 1: Lommel-Seeliger Equalized
          Channel 2: Phase Congruency or Normalized Gradient
        """
        h, w = raw_arr.shape[:2]
        
        # Norm channel 0
        s0 = raw_arr - raw_arr.min()
        denom0 = raw_arr.max() - raw_arr.min()
        c0 = s0 / (denom0 + 1e-6)

        # Norm channel 1
        s1 = ls_arr - ls_arr.min()
        denom1 = ls_arr.max() - ls_arr.min()
        c1 = s1 / (denom1 + 1e-6)

        # Channel 2
        if self.compute_pc:
            c2 = self.pc_extractor.compute(c0)
        else:
            gx = cv2.Sobel(c0, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(c0, cv2.CV_32F, 0, 1, ksize=3)
            c2 = np.sqrt(gx**2 + gy**2)
            denom2 = c2.max() - c2.min()
            c2 = (c2 - c2.min()) / (denom2 + 1e-6)

        return np.stack([c0, c1, c2], axis=0).astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        pair_dir = row["pair_dir"]
        pair_path = os.path.join(self.pairs_dir, pair_dir)

        # Load native 512x512 images (STRICTLY NO CROPPING)
        source_raw = self._load_image(pair_path, "source")
        ref_raw = self._load_image(pair_path, "reference")

        # Ensure exact (512, 512)
        if source_raw.shape != (512, 512):
            source_raw = cv2.resize(source_raw, (512, 512), interpolation=cv2.INTER_LINEAR)
        if ref_raw.shape != (512, 512):
            ref_raw = cv2.resize(ref_raw, (512, 512), interpolation=cv2.INTER_LINEAR)

        # Load Lommel-Seeliger
        source_ls = self._load_ls_image(pair_path, "source", source_raw)
        ref_ls = self._load_ls_image(pair_path, "reference", ref_raw)
        if source_ls.shape != (512, 512):
            source_ls = cv2.resize(source_ls, (512, 512), interpolation=cv2.INTER_LINEAR)
        if ref_ls.shape != (512, 512):
            ref_ls = cv2.resize(ref_ls, (512, 512), interpolation=cv2.INTER_LINEAR)

        if self.tri_channel:
            source_tensor = torch.from_numpy(self._build_tri_channel(source_raw, source_ls)).float()
            ref_tensor = torch.from_numpy(self._build_tri_channel(ref_raw, ref_ls)).float()
        else:
            s_norm = (source_raw - source_raw.min()) / (source_raw.max() - source_raw.min() + 1e-6)
            r_norm = (ref_raw - ref_raw.min()) / (ref_raw.max() - ref_raw.min() + 1e-6)
            source_tensor = torch.from_numpy(s_norm).unsqueeze(0).float()
            ref_tensor = torch.from_numpy(r_norm).unsqueeze(0).float()

        # Solar Ephemeris & Scale
        az_s = float(row["sun_azimuth_source"]) if pd.notnull(row["sun_azimuth_source"]) else 90.0
        az_r = float(row["sun_azimuth_ref"]) if pd.notnull(row["sun_azimuth_ref"]) else 90.0
        el_s = float(row["sun_elevation_source"]) if pd.notnull(row["sun_elevation_source"]) else 45.0
        el_r = float(row["sun_elevation_ref"]) if pd.notnull(row["sun_elevation_ref"]) else 45.0
        
        delta_az_rad = np.radians((az_r - az_s) % 360.0)
        el_s_rad = np.radians(el_s)
        el_r_rad = np.radians(el_r)
        
        # 4D Ephemeris Tensor: [sin(delta_az), cos(delta_az), sin(el_s), sin(el_r)]
        ephemeris_vec = torch.tensor([
            np.sin(delta_az_rad),
            np.cos(delta_az_rad),
            np.sin(el_s_rad),
            np.sin(el_r_rad)
        ], dtype=torch.float32)

        res_s = float(row["source_res_m"]) if pd.notnull(row["source_res_m"]) else 1.0
        res_r = float(row["ref_res_m"]) if pd.notnull(row["ref_res_m"]) else 1.0

        return {
            "source": source_tensor,         # [3, 512, 512] or [1, 512, 512]
            "reference": ref_tensor,       # [3, 512, 512] or [1, 512, 512]
            "ephemeris": ephemeris_vec,     # [4]
            "pair_dir": pair_dir,
            "sensor_pair": str(row["sensor_pair"]),
            "scale": str(row["scale"]),
            "orig_pair": str(row["orig_pair"]),
            "source_res_m": res_s,
            "ref_res_m": res_r,
            "source_raw": torch.from_numpy(source_raw).float(),
            "ref_raw": torch.from_numpy(ref_raw).float()
        }
