"""
4D Continuous Fourier Solar Ephemeris Positional Embeddings.
Projects solar azimuth, elevation, and incidence angles into transformer feature space.
"""

import math
from typing import Optional, Tuple, Dict, Any, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierEphemerisEmbedding(nn.Module):
    """
    Encodes 4D solar vector v = [sin(az), cos(az), sin(el), cos(inc)]
    into d_model dimensional continuous Fourier positional embeddings.
    """

    def __init__(self, in_dim: int = 4, num_frequencies: int = 6, d_model: int = 128):
        super().__init__()
        self.in_dim = in_dim
        self.num_frequencies = num_frequencies
        self.d_model = d_model
        
        total_freq_dim = in_dim * 2 * num_frequencies
        self.mlp = nn.Sequential(
            nn.Linear(total_freq_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, solar_vector: torch.Tensor) -> torch.Tensor:
        """
        Args:
            solar_vector: (B, 4) or (4,) tensor
        Returns:
            embedding: (B, d_model) tensor
        """
        if solar_vector.ndim == 1:
            solar_vector = solar_vector.unsqueeze(0)
            
        B, D = solar_vector.shape
        device = solar_vector.device
        
        freq_bands = 2.0 ** torch.arange(self.num_frequencies, device=device, dtype=torch.float32) * math.pi
        # (B, 4, 1) * (1, 1, num_frequencies) -> (B, 4, num_frequencies)
        scaled = solar_vector.unsqueeze(-1) * freq_bands.view(1, 1, -1)
        sin_part = torch.sin(scaled).view(B, -1)
        cos_part = torch.cos(scaled).view(B, -1)
        
        fourier_features = torch.cat([sin_part, cos_part], dim=-1)
        embedding = self.mlp(fourier_features)
        return embedding


class LunarGeoSolarEmbedding(nn.Module):
    """
    Continuous Multi-Modal Planetary Context Embedding:
      - 4D Solar Ephemeris: [sin(az), cos(az), sin(el), cos(inc)]
      - 4D Lunar Geodetic:  [sin(lat), cos(lat), sin(lon), cos(lon)]
      - 1D Scale Log-Ratio: log(GSD_src / GSD_ref)
    Unifies solar illumination angles, orbital ground coordinates, and spatial scale
    into a joint continuous d_model dimensional embedding.
    """

    def __init__(self, in_dim: int = 9, num_frequencies: int = 6, d_model: int = 128):
        super().__init__()
        self.in_dim = in_dim
        self.num_frequencies = num_frequencies
        self.d_model = d_model

        total_freq_dim = in_dim * 2 * num_frequencies
        self.mlp = nn.Sequential(
            nn.Linear(total_freq_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    @staticmethod
    def build_geo_solar_vector(
        solar_vec: Optional[torch.Tensor] = None,
        geo_coords_deg: Optional[Tuple[float, float]] = None,
        scale_ratio: Optional[float] = None,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """
        Constructs a normalized 9D context vector on target device.
        """
        vec = torch.zeros(9, dtype=torch.float32, device=device)
        if solar_vec is not None:
            s = solar_vec.detach().to(device).squeeze()
            if s.numel() >= 4:
                vec[:4] = s[:4]
            elif s.numel() > 0:
                vec[:s.numel()] = s
        else:
            vec[:4] = torch.tensor([0.7071, 0.7071, 0.5, 0.866], device=device)

        if geo_coords_deg is not None:
            lat_deg, lon_deg = geo_coords_deg
            lat_rad = math.radians(float(lat_deg))
            lon_rad = math.radians(float(lon_deg))
            vec[4] = math.sin(lat_rad)
            vec[5] = math.cos(lat_rad)
            vec[6] = math.sin(lon_rad)
            vec[7] = math.cos(lon_rad)

        if scale_ratio is not None and scale_ratio > 0:
            vec[8] = math.log(float(scale_ratio))

        return vec.unsqueeze(0)

    def forward(
        self,
        context_vec: Optional[torch.Tensor] = None,
        solar_vec: Optional[torch.Tensor] = None,
        geo_coords_deg: Optional[Tuple[float, float]] = None,
        scale_ratio: Optional[float] = None,
    ) -> torch.Tensor:
        if context_vec is None:
            dev = self.mlp[0].weight.device
            context_vec = self.build_geo_solar_vector(solar_vec, geo_coords_deg, scale_ratio, device=dev)
        elif context_vec.ndim == 1:
            context_vec = context_vec.unsqueeze(0)

        B, D = context_vec.shape
        device = context_vec.device

        # Pad or truncate to self.in_dim
        if D < self.in_dim:
            pad = torch.zeros((B, self.in_dim - D), dtype=context_vec.dtype, device=device)
            context_vec = torch.cat([context_vec, pad], dim=-1)
        elif D > self.in_dim:
            context_vec = context_vec[:, :self.in_dim]

        freq_bands = 2.0 ** torch.arange(self.num_frequencies, device=device, dtype=torch.float32) * math.pi
        scaled = context_vec.unsqueeze(-1) * freq_bands.view(1, 1, -1)
        sin_part = torch.sin(scaled).view(B, -1)
        cos_part = torch.cos(scaled).view(B, -1)

        fourier_features = torch.cat([sin_part, cos_part], dim=-1)
        return self.mlp(fourier_features)

