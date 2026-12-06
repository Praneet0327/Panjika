# Panjika Lunar Datasets

Large planetary satellite rasters (`.img`, `.qub`, `.npy`, `.tif`, `.png` multi-mission archives) are intentionally **excluded from Git** to keep the repository fast, clean, and lightweight.

## What Is Included Here
- `panjika_annotated_index.json` — Lightweight MD5/coordinate metadata index for fast disjoint-terrain verification in Panjika Studio.
- `splits/` — Deterministic train/validation/test CSV splits ensuring zero spatial or multi-scale data leakage.
- `annotated_dataset.py`, `xfactor_dataset.py`, `processed_dataset.py`, `spatial_bins_dataset.py` — PyTorch / NumPy dataset loaders for the multi-modal lunar archives.

## Hosting & Attaching Datasets (Kaggle / External Storage)

If you host the datasets externally (recommended: **Kaggle Datasets** for free versioning, public DOIs, and direct Python/CLI downloads):

1. **Panjika Annotated Dataset** (24 multi-sensor curated ground-truth pairs across 4 strata: `CH2_TMC2 vs LRO_NAC`, `CH2_TMC2 vs SELENE_TC`, `IIRS vs LRO_NAC`, `IIRS vs SELENE_MI`):
   Place the extracted folder either alongside the cloned repo or inside `data/`:
   ```text
   Selenographia/
   ├── Panjika/
   └── Panjika Annotated Dataset/
   ```
   Or set the environment variable before launching:
   ```bash
   export PANJIKA_DATASET_DIR="/path/to/Panjika Annotated Dataset"
   ```

2. **X-Factor Curated Multi-Modal Lunar Pairs** (1,122 curated $512 \times 512$ pairs across train/val/test):
   Place alongside the repo or pass `--base-dir` to `XFactorDataset(base_dir="/path/to/X-Factor")`.

> **Tip**: Panjika Studio (`app/panjika_studio.py`) and the CLI (`register.py`) work **out-of-the-box without downloading any dataset** — you can upload any `.png`, `.jpg`, `.tif`, or `.npy` source/reference pair directly in Custom Upload mode.
