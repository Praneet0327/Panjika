"""
Multi-Modal Sensor Adapters for Chandrayaan-2 (OHRC, TMC-2, IIRS) and Lunar References (LRO NAC, SELENE).
Harmonizes hyperspectral cubes and panchromatic line-scan images into unified representations.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from typing import Union, Tuple, Dict, Any, Optional


class IIRSAdapter(nn.Module):
    """
    Dual-stream adapter for Chandrayaan-2 256-band IIRS hyperspectral data.
    - Stream 1: Pseudo-panchromatic synthesis (VNIR bands 1-15 optical synthesis).
    - Stream 2: 1D Spectral Bottleneck (256 channels -> 16 latent spectral features).
    """

    def __init__(self, in_channels: int = 256, bottleneck_channels: int = 16):
        super().__init__()
        self.in_channels = in_channels
        self.bottleneck_channels = bottleneck_channels
        self.spectral_bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(64, bottleneck_channels, kernel_size=1),
            nn.BatchNorm2d(bottleneck_channels),
        )

    def synthesize_pseudo_pan(self, cube: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """
        Synthesizes a 2D optical panchromatic image from the 256-band IIRS cube.
        Averages high-SNR VNIR bands (typically bands 0 to 15, ~800-1100 nm).
        """
        if isinstance(cube, torch.Tensor):
            cube_np = cube.detach().cpu().numpy()
        else:
            cube_np = cube

        if cube_np.ndim == 3:
            # Check if bands are first (C, H, W) or last (H, W, C)
            if cube_np.shape[0] == self.in_channels or cube_np.shape[0] > 30:
                vnir_slice = cube_np[:15, :, :]
                pseudo_pan = np.nanmean(vnir_slice, axis=0)
            else:
                vnir_slice = cube_np[:, :, :15]
                pseudo_pan = np.nanmean(vnir_slice, axis=-1)
        elif cube_np.ndim == 2:
            pseudo_pan = cube_np
        else:
            pseudo_pan = np.nanmean(cube_np, axis=1 if cube_np.ndim == 4 else 0)

        # Replace NaNs/Infs
        pseudo_pan = np.nan_to_num(pseudo_pan, nan=0.0, posinf=1.0, neginf=0.0)

        # Robust contrast stretch to [0, 1]
        p1, p99 = np.percentile(pseudo_pan, (1, 99))
        if p99 > p1:
            pseudo_pan = np.clip((pseudo_pan - p1) / (p99 - p1), 0.0, 1.0)
        else:
            pseudo_pan = np.zeros_like(pseudo_pan)

        return pseudo_pan.astype(np.float32)

    def forward(self, cube: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            cube: (B, 256, H, W) float tensor
        Returns:
            pseudo_pan: (B, 1, H, W)
            spectral_feat: (B, bottleneck_channels, H, W)
        """
        if cube.ndim == 3:
            cube = cube.unsqueeze(0)
        # Stream 1
        pseudo_pan = torch.mean(cube[:, :15, :, :], dim=1, keepdim=True)
        # Stream 2
        spectral_feat = self.spectral_bottleneck(cube)
        return pseudo_pan, spectral_feat


class PanchromaticAdapter:
    """
    Standardizer for optical panchromatic lunar imagery:
    Chandrayaan-2 OHRC (~0.25 m), TMC-2 (~5 m), LRO NAC (~0.5-1.5 m), SELENE TC (~10 m).
    """

    @staticmethod
    def destripe_pushbroom(img: np.ndarray, orientation: str = "vertical") -> np.ndarray:
        """
        Removes line-scan pushbroom detector column/row striping artifacts
        using median difference subtraction along the scan direction.
        """
        cleaned = img.copy()
        if orientation == "vertical":  # strips along columns
            col_medians = np.nanmedian(cleaned, axis=0)
            global_median = np.nanmedian(cleaned)
            stripe_pattern = col_medians - global_median
            cleaned = cleaned - stripe_pattern[np.newaxis, :]
        else:  # strips along rows
            row_medians = np.nanmedian(cleaned, axis=1)
            global_median = np.nanmedian(cleaned)
            stripe_pattern = row_medians - global_median
            cleaned = cleaned - stripe_pattern[:, np.newaxis]
        return cleaned

    @staticmethod
    def normalize(img: np.ndarray, do_destripe: bool = True) -> np.ndarray:
        """
        Normalizes any bit-depth (8, 10, 12, 16 bit) lunar image into float32 [0, 1]
        with robust outlier clipping and optional destriping.
        """
        if img.ndim == 3:
            if img.shape[-1] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
            elif img.shape[-1] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                img = img[..., 0]
        arr = img.astype(np.float32)

        # Ignore zeros / no-data
        valid_mask = arr > 0
        if not np.any(valid_mask):
            return np.zeros_like(arr, dtype=np.float32)

        if do_destripe and arr.shape[0] > 50 and arr.shape[1] > 50:
            arr = PanchromaticAdapter.destripe_pushbroom(arr)

        valid_vals = arr[valid_mask]
        p1, p99 = np.percentile(valid_vals, (1, 99))
        if p99 > p1:
            stretched = np.clip((arr - p1) / (p99 - p1), 0.0, 1.0)
        else:
            stretched = np.zeros_like(arr)

        stretched[~valid_mask] = 0.0
        return stretched.astype(np.float32)


class SensorModalityNormalizer:
    """
    Unified entry point for ingesting any lunar sensor image into MoonX format.
    """

    def __init__(self):
        self.iirs_adapter = IIRSAdapter()
        self.pan_adapter = PanchromaticAdapter()

    def process_input(
        self,
        raw_data: np.ndarray,
        sensor_type: str = "OHRC",
        pixel_res: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Produces standardized representation:
        {
            'image': np.ndarray (H, W) in [0, 1],
            'valid_mask': np.ndarray (H, W) bool,
            'sensor': str,
            'pixel_res': float,
        }
        """
        sensor = sensor_type.upper()
        if "IIR" in sensor:
            image = self.iirs_adapter.synthesize_pseudo_pan(raw_data)
            gsd = pixel_res if pixel_res > 10.0 else 80.0
        else:
            image = self.pan_adapter.normalize(raw_data)
            if "OHR" in sensor:
                gsd = pixel_res if pixel_res < 1.0 else 0.25
            elif "TMC" in sensor:
                gsd = pixel_res if 2.0 <= pixel_res <= 10.0 else 5.0
            elif "NAC" in sensor:
                gsd = pixel_res if 0.4 <= pixel_res <= 3.0 else 0.5
            elif "TC" in sensor or "SELENE" in sensor:
                gsd = pixel_res if 5.0 <= pixel_res <= 25.0 else 10.0
            else:
                gsd = pixel_res

        valid_mask = image > 0.01

        return {
            "image": image,
            "valid_mask": valid_mask,
            "sensor": sensor,
            "pixel_res": gsd,
        }
