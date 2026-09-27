"""
4D Continuous Fourier Solar Ephemeris Positional Embeddings.
Projects solar azimuth, elevation, and incidence angles into transformer feature space.
"""

import math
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
