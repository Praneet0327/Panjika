"""
Lommel-Seeliger Photometric Normalization and Illumination-Invariant Phase Congruency.
Engineered to neutralize severe solar azimuth and low elevation lighting discrepancies.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from typing import Union, Tuple, Optional


class LommelSeeligerNormalizer(nn.Module):
    """
    Normalizes planetary surface reflectance using the Lommel-Seeliger scattering law:
        f(i, e) = mu_0 / (mu_0 + mu)
    where:
        mu_0 = cos(incidence_angle)
        mu   = cos(emission_angle)
    """

    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        img: Union[np.ndarray, torch.Tensor],
        incidence_deg: float = 45.0,
        emission_deg: float = 0.0,
    ) -> Union[np.ndarray, torch.Tensor]:
        is_numpy = isinstance(img, np.ndarray)
        if is_numpy:
            tensor_img = torch.from_numpy(img).float()
        else:
            tensor_img = img.float()

        # Angles in radians
        i_rad = math.radians(min(max(incidence_deg, 0.0), 89.9))
        e_rad = math.radians(min(max(emission_deg, 0.0), 89.9))

        mu_0 = math.cos(i_rad)
        mu = math.cos(e_rad)

        ls_factor = mu_0 / (mu_0 + mu + self.eps)

        # Normalize
        normalized = tensor_img / (ls_factor + self.eps)

        if is_numpy:
            return normalized.cpu().numpy()
        return normalized


class PhaseCongruencyExtractor:
    """
    Computes illumination-invariant structural Phase Congruency (Kovesi's energy model)
    using a multi-scale, multi-orientation 2D Log-Gabor filter bank.
    
    Phase Congruency peaks at structural crater rims, ridges, and slopes
    regardless of whether they are illuminated from the east or west!
    """

    def __init__(
        self,
        n_scales: int = 3,
        n_orientations: int = 4,
        min_wavelength: float = 3.0,
        mult: float = 2.0,
        sigma_on_f: float = 0.55,
        k: float = 2.0,
        cut_off: float = 0.5,
        g: float = 10.0,
    ):
        self.n_scales = n_scales
        self.n_orientations = n_orientations
        self.min_wavelength = min_wavelength
        self.mult = mult
        self.sigma_on_f = sigma_on_f
        self.k = k
        self.cut_off = cut_off
        self.g = g

    def compute(self, img: np.ndarray) -> np.ndarray:
        """
        Calculates 2D Phase Congruency map for an input grayscale image (float32, [0, 1]).
        Returns array of shape (H, W) in [0, 1].
        """
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = img.astype(np.float32)
        if img.max() > 1.0:
            img = img / 255.0

        rows, cols = img.shape

        # Construct spatial frequency grids
        y_vec = (np.arange(rows, dtype=np.float32) - rows // 2) / float(max(1, rows))
        x_vec = (np.arange(cols, dtype=np.float32) - cols // 2) / float(max(1, cols))
        X, Y = np.meshgrid(x_vec, y_vec)
        radius = np.sqrt(X ** 2 + Y ** 2)
        radius[rows // 2, cols // 2] = 1.0  # Avoid div by zero
        radius = np.maximum(radius, 1e-6)

        theta = np.arctan2(-Y, X)
        sintheta = np.sin(theta)
        costheta = np.cos(theta)

        # Low-pass filter to prevent edge ringing
        lp = 1.0 / (1.0 + (radius / 0.45) ** (2 * 4))

        img_fft = np.fft.fftshift(np.fft.fft2(img))

        total_energy = np.zeros((rows, cols), dtype=np.float32)
        total_amplitude = np.zeros((rows, cols), dtype=np.float32)

        for o in range(self.n_orientations):
            angle = o * math.pi / self.n_orientations
            ds = sintheta * math.cos(angle) - costheta * math.sin(angle)
            dc = costheta * math.cos(angle) + sintheta * math.sin(angle)
            dtheta = np.abs(np.arctan2(ds, dc))
            spread = np.exp(-(dtheta ** 2) / (2 * (math.pi / self.n_orientations / 1.2) ** 2))

            sum_e = np.zeros((rows, cols), dtype=np.float32)
            sum_o = np.zeros((rows, cols), dtype=np.float32)
            sum_an = np.zeros((rows, cols), dtype=np.float32)

            for s in range(self.n_scales):
                wavelength = self.min_wavelength * (self.mult ** s)
                fo = 1.0 / wavelength
                log_gabor = np.exp(-((np.log(radius / fo)) ** 2) / (2 * (np.log(self.sigma_on_f)) ** 2))
                log_gabor[rows // 2, cols // 2] = 0.0
                filter_val = log_gabor * spread * lp

                # Convolve in frequency domain
                res = np.fft.ifft2(np.fft.ifftshift(img_fft * filter_val))
                e = np.real(res)
                o_resp = np.imag(res)
                an = np.sqrt(e ** 2 + o_resp ** 2)

                sum_an += an
                sum_e += e
                sum_o += o_resp

            # Local energy for this orientation
            energy = np.sqrt(sum_e ** 2 + sum_o ** 2)
            total_energy += energy
            total_amplitude += sum_an

        eps = 1e-4
        pc = np.maximum(0.0, total_energy - 0.05 * total_amplitude.mean()) / (total_amplitude + eps)
        pc = np.clip(pc, 0.0, 1.0)
        return pc.astype(np.float32)


def apply_clahe(img: np.ndarray, clip_limit: float = 3.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization to enhance shadowed craters.
    """
    if img.ndim == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img.copy()

    # Convert to 8-bit for OpenCV CLAHE
    if img_gray.dtype != np.uint8:
        p1, p99 = np.percentile(img_gray, (1, 99))
        img_stretched = np.clip((img_gray - p1) / (p99 - p1 + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    else:
        img_stretched = img_gray

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced = clahe.apply(img_stretched)
    return enhanced.astype(np.float32) / 255.0


def compute_shadow_mask(img: np.ndarray, threshold: float = 0.08) -> np.ndarray:
    """
    Flags deeply shadowed regions where SNR is zero.
    Returns boolean mask: True for valid illuminated pixels, False for dark shadow voids.
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    if gray.max() > 1.0:
        gray = gray / 255.0
    return (gray > threshold).astype(bool)
