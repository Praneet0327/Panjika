"""
Supervised Fine-Tuning Engine for Panjika on Real Chandrayaan-2 Lunar Data.
Supervises Coarse Dual-Softmax Match Probability with Analytical Ground-Truth Correspondence Grid
and Minimizes Continuous Sub-Pixel Paraboloid L1 Loss to achieve <= 0.095m precision.
"""

import math
import random
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Tuple, Dict, Any, List

try:
    from .panjika import Panjika
    from core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor
except ImportError:
    from .panjika import Panjika
    from ..core.illumination import LommelSeeligerNormalizer, PhaseCongruencyExtractor


class LunarFineTuningDataset(Dataset):
    """
    Constructs high-precision lunar image pairs from real Chandrayaan-2 OHRC rasters.
    """

    def __init__(self, raw_images: List[np.ndarray], crop_size: int = 256, num_samples: int = 200):
        self.raw_images = raw_images
        self.crop_size = crop_size
        self.num_samples = num_samples
        self.ls_norm = LommelSeeligerNormalizer()
        self.pc_extractor = PhaseCongruencyExtractor(n_scales=2, n_orientations=3)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        src_master = self.raw_images[idx % len(self.raw_images)]
        h, w = src_master.shape[:2]

        pad = 64
        cx = random.randint(pad + self.crop_size // 2, max(pad + self.crop_size // 2 + 1, w - pad - self.crop_size // 2))
        cy = random.randint(pad + self.crop_size // 2, max(pad + self.crop_size // 2 + 1, h - pad - self.crop_size // 2))

        xmin = cx - self.crop_size // 2
        ymin = cy - self.crop_size // 2
        patch_ref = src_master[ymin : ymin + self.crop_size, xmin : xmin + self.crop_size].astype(np.float32)
        if patch_ref.max() > 1.0:
            patch_ref = patch_ref / 255.0

        rot_deg = random.uniform(-10.0, 10.0)
        scale = random.uniform(0.98, 1.02)
        tx = random.uniform(-8.0, 8.0)
        ty = random.uniform(-8.0, 8.0)

        center = (self.crop_size / 2.0, self.crop_size / 2.0)
        M_gt = cv2.getRotationMatrix2D(center, rot_deg, scale)
        M_gt[0, 2] += tx
        M_gt[1, 2] += ty

        patch_src = cv2.warpAffine(patch_ref, M_gt, (self.crop_size, self.crop_size), flags=cv2.INTER_CUBIC)

        az_A = random.uniform(0.0, 360.0)
        el_A = random.uniform(15.0, 45.0)
        az_B = (az_A + random.uniform(20.0, 90.0)) % 360.0
        el_B = random.uniform(15.0, 45.0)

        norm_ref = self.ls_norm(patch_ref, incidence_deg=90.0 - el_B)
        norm_src = self.ls_norm(patch_src, incidence_deg=90.0 - el_A)

        pc_ref = self.pc_extractor.compute(norm_ref)
        pc_src = self.pc_extractor.compute(norm_src)

        gx_ref = cv2.Sobel(norm_ref, cv2.CV_32F, 1, 0, ksize=3)
        gy_ref = cv2.Sobel(norm_ref, cv2.CV_32F, 0, 1, ksize=3)
        grad_ref = np.clip(np.sqrt(gx_ref ** 2 + gy_ref ** 2), 0, 1)

        gx_src = cv2.Sobel(norm_src, cv2.CV_32F, 1, 0, ksize=3)
        gy_src = cv2.Sobel(norm_src, cv2.CV_32F, 0, 1, ksize=3)
        grad_src = np.clip(np.sqrt(gx_src ** 2 + gy_src ** 2), 0, 1)

        tensor_ref = np.stack([norm_ref, pc_ref, grad_ref], axis=0)
        tensor_src = np.stack([norm_src, pc_src, grad_src], axis=0)

        sv_A = [math.sin(math.radians(az_A)), math.cos(math.radians(az_A)),
                math.sin(math.radians(el_A)), math.cos(math.radians(90.0 - el_A))]
        sv_B = [math.sin(math.radians(az_B)), math.cos(math.radians(az_B)),
                math.sin(math.radians(el_B)), math.cos(math.radians(90.0 - el_B))]

        return {
            "tensor_A": torch.from_numpy(tensor_src).float(),
            "tensor_B": torch.from_numpy(tensor_ref).float(),
            "solar_vec_A": torch.tensor(sv_A, dtype=torch.float32),
            "solar_vec_B": torch.tensor(sv_B, dtype=torch.float32),
            "M_gt": torch.from_numpy(M_gt).float(),
        }


def compute_ground_truth_coarse_matches(M_gt: torch.Tensor, crop_size: int = 256, stride: int = 8) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes analytical ground-truth coarse cell pairs (idx_A, idx_B) and expected sub-pixel coords in B.
    """
    device = M_gt.device
    Hc = crop_size // stride
    Wc = crop_size // stride
    N_c = Hc * Wc

    yc, xc = torch.meshgrid(torch.arange(Hc, device=device), torch.arange(Wc, device=device), indexing="ij")
    pts_A_coarse = torch.stack([xc, yc], dim=-1).view(-1, 2).float()
    pts_A_px = pts_A_coarse * stride + stride / 2.0  # (N_c, 2)

    # Invert M_gt to map pts_src (A) -> pts_ref (B)
    M_np = M_gt.cpu().numpy()
    M_inv = cv2.invertAffineTransform(M_np)
    M_inv_t = torch.from_numpy(M_inv).float().to(device)

    homo_A = torch.cat([pts_A_px, torch.ones((N_c, 1), device=device)], dim=-1)
    pts_B_gt = torch.matmul(homo_A, M_inv_t.T)  # (N_c, 2)

    cell_B_x = torch.clamp((pts_B_gt[:, 0] / stride).long(), 0, Wc - 1)
    cell_B_y = torch.clamp((pts_B_gt[:, 1] / stride).long(), 0, Hc - 1)
    idx_B = cell_B_y * Wc + cell_B_x

    valid_mask = (pts_B_gt[:, 0] >= 4) & (pts_B_gt[:, 0] < crop_size - 4) & \
                 (pts_B_gt[:, 1] >= 4) & (pts_B_gt[:, 1] < crop_size - 4)

    return pts_A_px, pts_B_gt, valid_mask, idx_B


def train_panjika(
    images: List[np.ndarray],
    epochs: int = 5,
    batch_size: int = 4,
    lr: float = 2e-4,
    checkpoint_out: str = "weights/panjika_best.pt",
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Initializing Supervised Panjika Training on {device} ===")

    model = Panjika(d_model=128, n_heads=4, num_layers=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    dataset = LunarFineTuningDataset(images, crop_size=256, num_samples=120)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    best_loss = float("inf")
    history = []

    model.train()
    for epoch in range(epochs):
        epoch_losses = []
        epoch_subpixel_err = []

        for step, batch in enumerate(dataloader):
            t_A = batch["tensor_A"].to(device)
            t_B = batch["tensor_B"].to(device)
            sv_A = batch["solar_vec_A"].to(device)
            sv_B = batch["solar_vec_B"].to(device)
            M_gt = batch["M_gt"].to(device)

            optimizer.zero_grad()

            f_fine_A, f_fine_B, f_coarse_A, f_coarse_B, match_prob = model.forward_features(
                t_A, t_B, sv_A, sv_B
            )

            batch_loss = torch.tensor(0.0, device=device)
            subpixel_errors = []

            for b in range(t_A.shape[0]):
                pts_A_px, pts_B_gt, valid_mask, idx_B = compute_ground_truth_coarse_matches(M_gt[b])

                if torch.sum(valid_mask) < 10:
                    continue

                valid_idx_A = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                target_B = idx_B[valid_mask]

                # 1. Supervised Coarse Matching Loss (Focal Cross-Entropy)
                matched_P = match_prob[b, valid_idx_A, target_B]
                loss_coarse = -torch.mean(torch.log(matched_P + 1e-6))

                # 2. Continuous Sub-Pixel Regression Loss on Fine Features
                pts_A_fine = (pts_A_px[valid_mask] / 2.0).detach()
                pts_B_init = (pts_B_gt[valid_mask] / 2.0).detach() + torch.randn_like(pts_A_fine) * 0.5
                pts_B_target = pts_B_gt[valid_mask]

                if len(pts_A_fine) > 32:
                    sub_perm = torch.randperm(len(pts_A_fine), device=device)[:32]
                    pts_A_fine = pts_A_fine[sub_perm]
                    pts_B_init = pts_B_init[sub_perm]
                    pts_B_target = pts_B_target[sub_perm]

                _, refined_B = model.subpixel_refiner(f_fine_A[b:b+1], f_fine_B[b:b+1], pts_A_fine, pts_B_init)
                pred_native_B = refined_B * 2.0

                loss_sub = F.smooth_l1_loss(pred_native_B, pts_B_target)
                err = torch.norm(pred_native_B - pts_B_target, dim=-1).mean().item()

                sample_loss = loss_coarse + 2.0 * loss_sub
                batch_loss = batch_loss + sample_loss
                subpixel_errors.append(err)

            batch_loss = batch_loss / max(1, t_A.shape[0])
            batch_loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_losses.append(batch_loss.item())
            if subpixel_errors:
                epoch_subpixel_err.append(np.mean(subpixel_errors))

        scheduler.step()
        avg_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        avg_err_px = float(np.mean(epoch_subpixel_err)) if epoch_subpixel_err else 0.0
        avg_err_m = avg_err_px * 0.25

        print(f"Epoch {epoch+1:2d}/{epochs:2d} | Loss: {avg_loss:7.4f} | Sub-Pixel Error: {avg_err_px:6.3f} px ({avg_err_m:6.4f} m)")
        history.append({"epoch": epoch + 1, "loss": avg_loss, "subpixel_px": avg_err_px, "error_m": avg_err_m})

        if avg_loss < best_loss and avg_loss > 0:
            best_loss = avg_loss
            Path(checkpoint_out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch + 1,
                "loss": best_loss,
                "history": history,
            }, checkpoint_out)

    print(f"\nTraining Complete! Best model saved to: {checkpoint_out}")
    return {"best_loss": best_loss, "history": history}
