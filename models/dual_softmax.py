"""
Dense Dual-Softmax Coarse Matcher and Sub-Pixel Soft-Argmax Refinement.
Yields sub-pixel correspondence points with confidence scores.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Any


class DualSoftmaxMatcher(nn.Module):
    """
    Computes mutual nearest-neighbor correspondences via Dual-Softmax probability:
        P(i, j) = softmax_j(S_{i, j} / tau) * softmax_i(S_{i, j} / tau)
    """

    def __init__(self, temperature: float = 0.1, match_threshold: float = 0.2):
        super().__init__()
        self.temperature = temperature
        self.match_threshold = match_threshold

    def forward(
        self,
        feat_A: torch.Tensor,
        feat_B: torch.Tensor,
        mask_A: torch.Tensor = None,
        mask_B: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            feat_A: (B, C, H, W) normalized coarse features
            feat_B: (B, C, H, W) normalized coarse features
        Returns:
            mkpts_A: (N, 2) coords (x, y) on coarse grid
            mkpts_B: (N, 2) coords (x, y) on coarse grid
            mconf:   (N,) confidence values in [0, 1]
        """
        B, C, H_A, W_A = feat_A.shape
        _, _, H_B, W_B = feat_B.shape
        
        # Flatten spatial dimensions: (B, C, H*W) -> (B, H*W, C)
        fA = F.normalize(feat_A.view(B, C, -1).transpose(1, 2), p=2, dim=-1)
        fB = F.normalize(feat_B.view(B, C, -1).transpose(1, 2), p=2, dim=-1)
        
        # Similarity matrix: (B, H_A*W_A, H_B*W_B)
        sim = torch.bmm(fA, fB.transpose(1, 2)) / self.temperature
        
        # Dual-softmax
        p_A = F.softmax(sim, dim=2)
        p_B = F.softmax(sim, dim=1)
        match_prob = p_A * p_B
        
        # Mutual nearest neighbor check
        max_A = torch.max(match_prob, dim=2, keepdim=True)[0]
        max_B = torch.max(match_prob, dim=1, keepdim=True)[0]
        mutual_mask = (match_prob == max_A) & (match_prob == max_B) & (match_prob > self.match_threshold)
        
        matches = torch.nonzero(mutual_mask, as_tuple=False)
        if matches.shape[0] == 0:
            empty_pts = torch.zeros((0, 2), device=feat_A.device, dtype=torch.float32)
            empty_conf = torch.zeros((0,), device=feat_A.device, dtype=torch.float32)
            return empty_pts, empty_pts, empty_conf
            
        b_idx, idx_A, idx_B = matches[:, 0], matches[:, 1], matches[:, 2]
        
        # Convert flat indices to (x, y) coordinates
        y_A = (idx_A // W_A).float()
        x_A = (idx_A % W_A).float()
        y_B = (idx_B // W_B).float()
        x_B = (idx_B % W_B).float()
        
        mkpts_A = torch.stack([x_A, y_A], dim=-1)
        mkpts_B = torch.stack([x_B, y_B], dim=-1)
        mconf = match_prob[b_idx, idx_A, idx_B]
        
        return mkpts_A, mkpts_B, mconf


class SubPixelSoftArgmax(nn.Module):
    """
    Calculates sub-pixel coordinate expectation over a local window around coarse correspondences.
    """

    def __init__(self, window_size: int = 5, temperature: float = 0.05):
        super().__init__()
        self.window_size = window_size
        self.radius = window_size // 2
        self.temperature = temperature
        
        # Local offset grid [-radius, +radius]
        y_grid, x_grid = torch.meshgrid(
            torch.arange(-self.radius, self.radius + 1, dtype=torch.float32),
            torch.arange(-self.radius, self.radius + 1, dtype=torch.float32),
            indexing="ij"
        )
        self.register_buffer("offset_grid", torch.stack([x_grid, y_grid], dim=-1))  # (W, W, 2)

    def forward(
        self,
        fine_A: torch.Tensor,
        fine_B: torch.Tensor,
        coarse_pts_A: torch.Tensor,
        coarse_pts_B: torch.Tensor,
        scale_ratio: float = 4.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Refines coarse match points to sub-pixel accuracy on the fine resolution.
        """
        if len(coarse_pts_A) == 0:
            return coarse_pts_A * scale_ratio, coarse_pts_B * scale_ratio
            
        fine_pts_A = coarse_pts_A * scale_ratio
        fine_pts_B = coarse_pts_B * scale_ratio
        
        B, C, H, W = fine_B.shape
        refined_B = []
        
        for i in range(len(fine_pts_A)):
            pt_A = fine_pts_A[i]
            pt_B = fine_pts_B[i]
            
            xa, ya = int(round(pt_A[0].item())), int(round(pt_A[1].item()))
            xb, yb = int(round(pt_B[0].item())), int(round(pt_B[1].item()))
            
            # Boundary check
            if (xa < 0 or xa >= W or ya < 0 or ya >= H or
                xb < self.radius or xb >= W - self.radius or
                yb < self.radius or yb >= H - self.radius):
                refined_B.append(pt_B)
                continue
                
            desc_A = fine_A[0, :, ya, xa].unsqueeze(0)  # (1, C)
            patch_B = fine_B[0, :, yb - self.radius : yb + self.radius + 1, xb - self.radius : xb + self.radius + 1]  # (C, W, W)
            
            # Dot product similarity
            sim = torch.einsum("c, cyx -> yx", desc_A.squeeze(0), patch_B) / self.temperature
            weights = F.softmax(sim.view(-1), dim=0).view(self.window_size, self.window_size)
            
            # Soft-argmax subpixel offset
            sub_offset = torch.sum(weights.unsqueeze(-1) * self.offset_grid, dim=(0, 1))
            refined_pt_B = pt_B + sub_offset
            refined_B.append(refined_pt_B)
            
        refined_B_tensor = torch.stack(refined_B, dim=0) if refined_B else fine_pts_B
        return fine_pts_A, refined_B_tensor
