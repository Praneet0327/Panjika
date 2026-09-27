"""
Lunar Geo-LoFTR: Geometry and Solar Ephemeris Conditioned Dense Feature Matcher.
Inherits the illumination robustness of NASA JPL's Geo-LoFTR and integrates
Fourier solar angle conditioning tailored for Chandrayaan-2 and Lunar reference imagery.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Any, Optional

from .ephemeris_embedding import FourierEphemerisEmbedding
from .dual_softmax import DualSoftmaxMatcher, SubPixelSoftArgmax


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
        )

    def forward(self, x):
        return self.conv(x)


class LunarBackboneFPN(nn.Module):
    """
    Feature Pyramid Network backbone extracting coarse (1/8 scale, C=128)
    and fine (1/2 scale, C=32) feature representations.
    """

    def __init__(self):
        super().__init__()
        self.b1 = ConvBlock(1, 32, stride=2)   # 1/2 scale
        self.b2 = ConvBlock(32, 64, stride=2)  # 1/4 scale
        self.b3 = ConvBlock(64, 128, stride=2) # 1/8 scale

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f_fine = self.b1(x)    # (B, 32, H/2, W/2)
        f2 = self.b2(f_fine)   # (B, 64, H/4, W/4)
        f_coarse = self.b3(f2) # (B, 128, H/8, W/8)
        return f_coarse, f_fine


class CrossAttentionLayer(nn.Module):
    """
    Multi-Head Attention layer with Solar Ephemeris Conditioning.
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, q_feat: torch.Tensor, kv_feat: torch.Tensor, ephemeris_cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N_q, D = q_feat.shape
        _, N_kv, _ = kv_feat.shape

        if ephemeris_cond is not None:
            q_feat = q_feat + ephemeris_cond.unsqueeze(1)
            kv_feat = kv_feat + ephemeris_cond.unsqueeze(1)

        norm_q = self.norm1(q_feat)
        norm_kv = self.norm1(kv_feat)

        Q = self.q_proj(norm_q).view(B, N_q, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(norm_kv).view(B, N_kv, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(norm_kv).view(B, N_kv, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, N_q, D)
        out = self.out_proj(out) + q_feat

        out = out + self.mlp(self.norm2(out))
        return out


class LunarGeoLoFTR(nn.Module):
    """
    Complete Lunar Geo-LoFTR Model.
    Supports pre-trained deep feature matching with Solar Ephemeris Conditioning.
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.d_model = d_model
        self.backbone = LunarBackboneFPN()
        self.ephemeris_embedder = FourierEphemerisEmbedding(d_model=d_model)

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "self_A": CrossAttentionLayer(d_model, n_heads),
                "self_B": CrossAttentionLayer(d_model, n_heads),
                "cross_AB": CrossAttentionLayer(d_model, n_heads),
                "cross_BA": CrossAttentionLayer(d_model, n_heads),
            })
            for _ in range(num_layers)
        ])

        self.coarse_matcher = DualSoftmaxMatcher(temperature=0.1, match_threshold=0.2)
        self.fine_refiner = SubPixelSoftArgmax(window_size=5, temperature=0.05)
        self.has_kornia = False

        try:
            import kornia.feature as KF
            self.kornia_loftr = KF.LoFTR(pretrained="outdoor")
            self.has_kornia = True
        except Exception:
            self.kornia_loftr = None

    def forward(
        self,
        img_A: torch.Tensor,
        img_B: torch.Tensor,
        solar_vec_A: Optional[torch.Tensor] = None,
        solar_vec_B: Optional[torch.Tensor] = None,
        use_pretrained_backbone: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            img_A: (B, 1, H, W) normalized moving image
            img_B: (B, 1, H, W) normalized reference image
            solar_vec_A: (B, 4) solar angle vector [sin(az), cos(az), sin(el), cos(inc)]
            solar_vec_B: (B, 4) solar angle vector
            use_pretrained_backbone: bool, defaults to True to leverage pretrained attention weights
        """
        if use_pretrained_backbone and self.has_kornia and self.kornia_loftr is not None:
            # Move kornia_loftr to same device and dtype as inputs
            if next(self.kornia_loftr.parameters()).device != img_A.device:
                self.kornia_loftr = self.kornia_loftr.to(img_A.device)
            input_dict = {"image0": img_A, "image1": img_B}
            res = self.kornia_loftr(input_dict)
            return {
                "pts_A": res["keypoints0"],
                "pts_B": res["keypoints1"],
                "confidence": res["confidence"],
            }

        # Standalone Lunar Geo-LoFTR pipeline
        f_coarse_A, f_fine_A = self.backbone(img_A)
        f_coarse_B, f_fine_B = self.backbone(img_B)

        B, C, HcA, WcA = f_coarse_A.shape
        _, _, HcB, WcB = f_coarse_B.shape
        seq_A = f_coarse_A.view(B, C, -1).transpose(1, 2)
        seq_B = f_coarse_B.view(B, C, -1).transpose(1, 2)

        e_cond_A = self.ephemeris_embedder(solar_vec_A) if solar_vec_A is not None else None
        e_cond_B = self.ephemeris_embedder(solar_vec_B) if solar_vec_B is not None else None

        for layer in self.layers:
            seq_A = layer["self_A"](seq_A, seq_A, e_cond_A)
            seq_B = layer["self_B"](seq_B, seq_B, e_cond_B)
            new_A = layer["cross_AB"](seq_A, seq_B, e_cond_B)
            new_B = layer["cross_BA"](seq_B, seq_A, e_cond_A)
            seq_A, seq_B = new_A, new_B

        f_coarse_A = seq_A.transpose(1, 2).view(B, C, HcA, WcA)
        f_coarse_B = seq_B.transpose(1, 2).view(B, C, HcB, WcB)

        coarse_A, coarse_B, mconf = self.coarse_matcher(f_coarse_A, f_coarse_B)

        if len(coarse_A) == 0:
            return {
                "pts_A": torch.zeros((0, 2), device=img_A.device),
                "pts_B": torch.zeros((0, 2), device=img_B.device),
                "confidence": torch.zeros((0,), device=img_A.device),
            }

        fine_A, fine_B = self.fine_refiner(f_fine_A, f_fine_B, coarse_A, coarse_B, scale_ratio=4.0)

        return {
            "pts_A": fine_A * 2.0,
            "pts_B": fine_B * 2.0,
            "confidence": mconf,
        }
