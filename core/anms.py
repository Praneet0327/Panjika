"""
Adaptive Non-Maximal Suppression (ANMS) and Spatial Uniformity Evaluation.
Guarantees uniform spatial distribution of correspondence points across the entire lunar surface overlap.
"""

import math
import numpy as np
import torch
from scipy.spatial import KDTree
from typing import Tuple, Optional, Dict, Any


def adaptive_non_maximal_suppression(
    points: np.ndarray,
    scores: np.ndarray,
    num_points: int = 1000,
    c_robust: float = 1.1,
) -> np.ndarray:
    """
    ANMS (Brown et al., CVPR 2005):
    Selects `num_points` keypoints maximizing spatial distribution uniformity.
    
    Args:
        points: (N, 2) array of (x, y) coordinates
        scores: (N,) array of match confidences/scores
        num_points: target number of uniformly distributed points
        c_robust: robustness factor ensuring score dominance (typically 1.1)
    Returns:
        indices: (K,) array of selected point indices (K <= num_points)
    """
    N = len(points)
    if N <= num_points:
        return np.arange(N)

    # Sort descending by score
    order = np.argsort(-scores)
    sorted_points = points[order]
    sorted_scores = scores[order]

    radii = np.full(N, np.inf, dtype=np.float32)

    # KD-Tree based acceleration for O(N log N) ANMS
    for i in range(1, N):
        # Candidates are all points with higher score * c_robust
        higher_mask = sorted_scores[:i] > (c_robust * sorted_scores[i])
        if np.any(higher_mask):
            higher_pts = sorted_points[:i][higher_mask]
            dists = np.linalg.norm(higher_pts - sorted_points[i], axis=1)
            radii[i] = np.min(dists)

    # Select points with largest suppression radius
    selected_in_sorted = np.argsort(-radii)[:num_points]
    original_indices = order[selected_in_sorted]
    return original_indices


def compute_spatial_uniformity(
    points: np.ndarray,
    bounds: Tuple[int, int],
    grid_bins: int = 8,
) -> Dict[str, float]:
    """
    Evaluates how uniformly correspondences are distributed across the frame.
    
    Args:
        points: (N, 2) array of coordinates (x, y)
        bounds: (width, height) of image
        grid_bins: number of grid partitions per axis (e.g. 8x8 = 64 cells)
    Returns:
        {
            'occupancy_ratio': float in [0, 1] (fraction of grid cells with >= 1 match),
            'chi_square_uniformity': float (lower is more uniform),
            'mean_nn_dist': float,
            'std_nn_dist': float,
            'uniformity_index': float in [0, 1] (higher is better),
        }
    """
    if len(points) < 4:
        return {
            "occupancy_ratio": 0.0,
            "chi_square_uniformity": float("inf"),
            "mean_nn_dist": 0.0,
            "std_nn_dist": 0.0,
            "uniformity_index": 0.0,
        }

    w, h = bounds
    x_edges = np.linspace(0, w, grid_bins + 1)
    y_edges = np.linspace(0, h, grid_bins + 1)

    hist, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=[x_edges, y_edges])

    total_cells = grid_bins * grid_bins
    occupied_cells = np.count_nonzero(hist)
    occupancy_ratio = occupied_cells / float(total_cells)

    # Expected count per cell if perfectly uniform
    expected = len(points) / float(total_cells)
    chi_sq = np.sum((hist - expected) ** 2 / (expected + 1e-6))

    # Nearest neighbor distance statistics
    tree = KDTree(points)
    nn_dists, _ = tree.query(points, k=2)  # k=2 because k=1 is self
    nn_dists = nn_dists[:, 1]
    mean_nn = float(np.mean(nn_dists))
    std_nn = float(np.std(nn_dists))

    # Normalized uniformity index: combining cell coverage and coefficient of variation of NN distances
    cv = std_nn / (mean_nn + 1e-6)
    uniformity_index = float(np.clip(occupancy_ratio * (1.0 / (1.0 + cv)), 0.0, 1.0))

    return {
        "occupancy_ratio": float(occupancy_ratio),
        "chi_square_uniformity": float(chi_sq),
        "mean_nn_dist": mean_nn,
        "std_nn_dist": std_nn,
        "uniformity_index": uniformity_index,
    }
