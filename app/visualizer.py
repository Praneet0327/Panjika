"""
Panjika Deep-Space Planetary Registration Visualizer.
Renders mission-grade visual registration products:
  - Dense correspondence vector rays with inlier/outlier classification
  - Alternating checkerboard alignment mosaics
  - Red-Cyan 3D stereo anaglyphs
  - Difference error heatmaps (Pre vs Post registration)
  - Interactive alpha-blended composites
"""

import numpy as np
import cv2
from typing import Tuple, Optional


def draw_correspondences(
    img_A: np.ndarray,
    img_B: np.ndarray,
    pts_A: np.ndarray,
    pts_B: np.ndarray,
    inlier_mask: Optional[np.ndarray] = None,
    max_draw: int = 150,
) -> np.ndarray:
    """Draws side-by-side match lines between image A (Moving) and image B (Reference)."""
    hA, wA = img_A.shape[:2]
    hB, wB = img_B.shape[:2]

    target_h = max(hA, hB)
    scaleA = target_h / float(hA)
    scaleB = target_h / float(hB)

    rA = cv2.resize(img_A, (int(wA * scaleA), target_h))
    rB = cv2.resize(img_B, (int(wB * scaleB), target_h))

    # Convert to 3-channel uint8
    def to_u8(im):
        if im.dtype != np.uint8:
            im = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        return im

    rA = to_u8(rA)
    rB = to_u8(rB)

    # Add a glowing divider line between panels
    divider = np.zeros((target_h, 4, 3), dtype=np.uint8)
    divider[:, :] = [255, 229, 0]  # Cyan in BGR

    canvas = np.hstack([rA, divider, rB])
    offset_x = rA.shape[1] + 4

    N = len(pts_A)
    if N == 0:
        return canvas

    indices = np.arange(N)
    if inlier_mask is not None and np.any(inlier_mask):
        inlier_indices = np.where(inlier_mask)[0]
        outlier_indices = np.where(~inlier_mask)[0]
        # Prioritize inliers
        if len(inlier_indices) > max_draw:
            indices = np.random.choice(inlier_indices, max_draw, replace=False)
        else:
            n_out = min(max_draw - len(inlier_indices), len(outlier_indices))
            if n_out > 0:
                out_sample = np.random.choice(outlier_indices, n_out, replace=False)
                indices = np.concatenate([inlier_indices, out_sample])
            else:
                indices = inlier_indices
    elif len(indices) > max_draw:
        indices = np.random.choice(indices, max_draw, replace=False)

    for idx in indices:
        ptA = (int(round(pts_A[idx][0] * scaleA)), int(round(pts_A[idx][1] * scaleA)))
        ptB = (int(round(pts_B[idx][0] * scaleB)) + offset_x, int(round(pts_B[idx][1] * scaleB)))

        is_inlier = inlier_mask[idx] if inlier_mask is not None else True
        if is_inlier:
            # Electric Cyan line with bright yellow keypoints
            color = (255, 229, 0)  # BGR
            cv2.line(canvas, ptA, ptB, color, 1, cv2.LINE_AA)
            cv2.circle(canvas, ptA, 3, (0, 230, 255), -1)
            cv2.circle(canvas, ptB, 3, (0, 230, 255), -1)
        else:
            # Neon Magenta/Crimson for outliers
            color = (80, 0, 220)  # BGR
            cv2.line(canvas, ptA, ptB, color, 1, cv2.LINE_AA)
            cv2.circle(canvas, ptA, 2, (100, 0, 255), -1)
            cv2.circle(canvas, ptB, 2, (100, 0, 255), -1)

    return canvas


def make_checkerboard(img1: np.ndarray, img2: np.ndarray, num_tiles: int = 8) -> np.ndarray:
    """Alternates squares of img1 and img2 in a checkerboard pattern for seam inspection."""
    h, w = min(img1.shape[0], img2.shape[0]), min(img1.shape[1], img2.shape[1])
    c1 = cv2.resize(img1, (w, h))
    c2 = cv2.resize(img2, (w, h))

    if c1.dtype != np.uint8:
        c1 = cv2.normalize(c1, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if c2.dtype != np.uint8:
        c2 = cv2.normalize(c2, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    if c1.ndim == 2:
        c1 = cv2.cvtColor(c1, cv2.COLOR_GRAY2RGB)
    if c2.ndim == 2:
        c2 = cv2.cvtColor(c2, cv2.COLOR_GRAY2RGB)

    board = np.zeros((h, w, 3), dtype=np.uint8)
    step_y = h / float(num_tiles)
    step_x = w / float(num_tiles)

    for i in range(num_tiles):
        for j in range(num_tiles):
            y1, y2 = int(round(i * step_y)), int(round((i + 1) * step_y))
            x1, x2 = int(round(j * step_x)), int(round((j + 1) * step_x))
            if (i + j) % 2 == 0:
                board[y1:y2, x1:x2] = c1[y1:y2, x1:x2]
            else:
                board[y1:y2, x1:x2] = c2[y1:y2, x1:x2]

    # Draw subtle grid lines along checker boundaries
    for i in range(1, num_tiles):
        y = int(round(i * step_y))
        x = int(round(i * step_x))
        cv2.line(board, (0, y), (w, y), (0, 180, 255), 1)
        cv2.line(board, (x, 0), (x, h), (0, 180, 255), 1)

    return board


def make_anaglyph(img_src: np.ndarray, img_ref: np.ndarray) -> np.ndarray:
    """
    Renders Red-Cyan Stereo Anaglyph.
    Red channel = Moving Source, Cyan (Green + Blue) = Reference Master.
    Perfect alignment produces neutral monochrome grey; residual parallax shows color fringing.
    """
    h, w = min(img_src.shape[0], img_ref.shape[0]), min(img_src.shape[1], img_ref.shape[1])
    s = cv2.resize(img_src, (w, h))
    r = cv2.resize(img_ref, (w, h))

    if s.dtype != np.uint8:
        s = cv2.normalize(s, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if r.dtype != np.uint8:
        r = cv2.normalize(r, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    if s.ndim == 3:
        s = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
    if r.ndim == 3:
        r = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)

    anaglyph = np.stack([s, r, r], axis=-1)
    return anaglyph


def make_difference_heatmap(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Computes absolute difference error map with Inferno cosmic colormap."""
    h, w = min(img1.shape[0], img2.shape[0]), min(img1.shape[1], img2.shape[1])
    c1 = cv2.resize(img1, (w, h)).astype(np.float32)
    c2 = cv2.resize(img2, (w, h)).astype(np.float32)

    c1 = cv2.normalize(c1, None, 0, 255, cv2.NORM_MINMAX)
    c2 = cv2.normalize(c2, None, 0, 255, cv2.NORM_MINMAX)

    diff = np.abs(c1 - c2)
    diff_u8 = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(diff_u8, cv2.COLORMAP_INFERNO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    return heatmap_rgb


def blend_images(img1: np.ndarray, img2: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Computes interactive alpha blend between two images."""
    h, w = min(img1.shape[0], img2.shape[0]), min(img1.shape[1], img2.shape[1])
    c1 = cv2.resize(img1, (w, h))
    c2 = cv2.resize(img2, (w, h))

    def to_rgb(im):
        if im.dtype != np.uint8:
            im = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
        return im

    c1 = to_rgb(c1)
    c2 = to_rgb(c2)
    blended = cv2.addWeighted(c1, alpha, c2, 1.0 - alpha, 0)
    return blended
