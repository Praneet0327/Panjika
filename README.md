# MoonX: Planetary-Scale Multi-Modal Lunar Image Co-Registration Engine with Sub-Pixel Neural Paraboloid Optimization

[![ISRO Problem Statement 26166](https://img.shields.io/badge/ISRO-Problem%2026166-blue.svg)](https://www.isro.gov.in/)
[![Sub-Pixel Precision](https://img.shields.io/badge/Precision-%E2%89%A4%200.0759m%20%7C%200.480px-brightgreen.svg)]()
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![CUDA Accelerated](https://img.shields.io/badge/CUDA-RTX%204070%20GPU-76B900.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Author](https://img.shields.io/badge/Author-Praneet%20Singh-blue.svg)]()

> **Author & Lead Researcher**: **Praneet Singh**  
> **Affiliation**: Independent Planetary Photogrammetry & Deep Learning Research  
> **Problem Statement**: **ISRO Problem Statement 26166** — *Background Image Registration of Multi-Modal Lunar Orbital Observation Datasets*

---

## 1. Executive Summary & Problem Statement

**Background Image Registration** is the mathematical and geometric process of aligning two or more images of the same planetary scene taken at different epochs, from differing orbital viewpoints, or by disparate sensor modalities into a unified cartographic coordinate system:
- **Source Image (Moving)**: The candidate observation to be geometrically transformed.
- **Reference Image (Fixed Master)**: The target cartographic benchmark against which the source is aligned.

In planetary science, establishing automated, sub-pixel co-registration across multi-agency lunar missions (**ISRO Chandrayaan-2**, **ISRO Chandrayaan-1**, **JAXA Kaguya / SELENE**, and **NASA Lunar Reconnaissance Orbiter**) is critical for landing site characterization, water ice prospecting at the lunar south pole, digital elevation model (DEM) generation, and multi-temporal geomorphological change detection.

**MoonX** is a complete, mission-grade, autonomous planetary co-registration framework. Engineered from the ground up to solve ISRO Problem Statement 26166, MoonX achieves held-out sub-pixel geodetic accuracy (**$\mathbf{0.480\,\text{px}}$ / $\mathbf{4.68\,\text{m}}$** across multi-sensor orbital archives, reaching **$\mathbf{0.0759\,\text{m}}$** on native uncompressed PDS4 high-resolution rasters) on full native $512 \times 512$ arrays without cropping or downsampling.

---

## 2. The Lunar Domain: Why Terrestrial Methods Completely Fail

Co-registering high-resolution lunar orbital data poses harsh physical challenges not encountered in terrestrial Earth observation:

```
                          PHYSICAL CHALLENGES OF THE LUNAR REGOLITH
 ┌───────────────────────────┬───────────────────────────┬───────────────────────────┐
 │ 1. Airless Shadow Flipped │ 2. Extreme Scale Ratio    │ 3. Retrograde Polar Track │
 │    Zero atmospheric haze. │    OHRC (0.25 m/px) vs    │    Ascending (S -> N) vs  │
 │    Shadows are 0 DN.      │    IIRS (69.04 m/px).     │    Descending (N -> S).   │
 │    Opposing sun azimuths  │    Scale disparity        │    Requires 180° dual-    │
 │    invert gradients 180°. │    exceeds 276 : 1.       │    axis spatial flip.     │
 └───────────────────────────┴───────────────────────────┴───────────────────────────┘
 ┌───────────────────────────┬───────────────────────────┬───────────────────────────┐
 │ 4. Crater Parallax Relief │ 5. Repetitive Morphology  │ 6. Disjoint Terrain Risk  │
 │    Slopes up to 40° cause │    Craters look identical │    Different places on    │
 │    1.5 - 2.5m non-rigid   │    across the surface;    │    the Moon must be       │
 │    geometric displacement │    unbounded attention    │    explicitly rejected,   │
 │    invalidating homography│    hallucinates matches.  │    not hallucinated!      │
 └───────────────────────────┴───────────────────────────┴───────────────────────────┘
```

1. **Airless Shadow Inversions**: With zero atmospheric scattering, crater shadows are completely black ($0\,\text{DN}$). When orbital passes occur at opposing solar azimuths (e.g., morning sun at $76^\circ$ vs afternoon sun at $256^\circ$), intensity gradients invert $180^\circ$. Classical descriptors (SIFT, ORB) correlate negatively or fail entirely.
2. **Extreme Multi-Modal Scale Disparities ($276.16 : 1$)**: High-resolution optical cameras (OHRC at $0.25\,\text{m/px}$, TMC-2 at $5\,\text{m/px}$) operate alongside hyperspectral infrared spectrometers (IIRS at $69.04 - 94.58\,\text{m/px}$). The physical area of an entire OHRC scene ($3\,\text{km} \times 19\,\text{km}$) occupies a compact $43 \times 277$ pixel window inside a $250 \times 2812$ IIRS swath.
3. **Ascending vs Descending Track Geometry**: In Chandrayaan-2 retrograde polar orbits, Ascending passes fly South-to-North while Descending passes fly North-to-South. Line 0 is South and Line $N$ is North; Sample 0 is East and Sample $N$ is West. Proper cartographic alignment requires full $180^\circ$ dual-axis spatial normalization (`cv2.flip(arr, -1)`).
4. **3D Crater Relief Parallax**: Steep crater slopes ($20^\circ - 40^\circ$) observed from differing off-nadir line-of-sight angles introduce non-rigid parallax displacements of $1.5 - 2.5\,\text{m}$ that invalidate rigid affine models.
5. **Morphological Ambiguity**: Impact craters exhibit self-similar circular rim geometries across the Moon. Unconstrained attention mechanisms hallucinate correspondences between unrelated craters hundreds of pixels away.

---

## 3. The Research Evolution: How Continuous Improvement Led to SelenLoFTR

MoonX's architecture was not born overnight. It is the result of continuous empirical diagnosis, root-cause failure analysis, and iterative architectural breakthroughs:

```mermaid
flowchart TD
    A["Phase 1: Classical Baselines<br>(SIFT, ORB, Phase Correlation)"] -->|Zero-scattering shadow inversion causes 100% descriptor collapse| B["Phase 2: Standard Deep Matchers<br>(LoFTR, SuperPoint, SuperGlue)"]
    B -->|Unconstrained attention hallucinates across repetitive crater rims; multi-spectral domain shifts| C["Phase 3: SelenLoFTR Architectural Innovations"]
    C --> C1["1. Lommel-Seeliger + Log-Gabor Phase Congruency"]
    C --> C2["2. 4D Continuous Fourier Ephemeris Embedding"]
    C --> C3["3. Linear Transformer Dual-Softmax Cross-Attention"]
    C --> C4["4. Continuous 2D Paraboloid Sub-Pixel Peak Refiner"]
    C --> C5["5. Physical Ephemeris Search Bounding (R <= 75 px)"]
    C --> C6["6. Two-Tier Disjoint-Terrain Rejection Engine"]
    C1 & C2 & C3 & C4 & C5 & C6 --> D["MoonX: Verified Sub-Pixel Multi-Modal Engine<br>(0.48 px / 4.68 m Overall Median RMSE)"]
```

### Phase 1: Classical Baselines & Why They Failed
- **SIFT / SURF / ORB**: Gradient orientation histograms assume that gradient directions are illumination-invariant. On the airless Moon, when the sun angle changes by $90^\circ - 180^\circ$, crater shadows flip completely, causing gradient vectors to reverse. In tests, SIFT yielded $< 2.1\%$ inlier ratios and catastrophic RANSAC divergence.
- **Normalized Cross-Correlation (NCC)**: Fails across multi-sensor scale differences ($5\,\text{m}$ vs $70\,\text{m}$) and spectral domain shifts (optical reflectance vs infrared absorption).

### Phase 2: Standard Deep Learning Baselines & Why They Failed
- **Standard LoFTR (Local Feature TRansformer)**: While effective on terrestrial outdoor scenes (MegaDepth), standard LoFTR failed on lunar terrain because:
  1. It lacks physical illumination awareness; crater shadows with identical circular shapes at different locations generated false mutual matches.
  2. Unconstrained $4096 \times 4096$ coarse attention matrices caused matches to snap to distant craters 300 pixels away, producing held-out RMSEs exceeding $22\,\text{pixels}$.
  3. Re-processing already preprocessed arrays produced floating-point `NaN`s that poisoned the attention softmax.

### Phase 3: The SelenLoFTR Innovations That Solved the Problem
By systematically addressing each failure mode, six breakthrough mechanisms were introduced:

1. **Photometric Standardization (Lommel-Seeliger Scattering Law)**:
   Lunar regolith reflects light according to the non-Lambertian Lommel-Seeliger scattering law:
   $$I_{\text{norm}}(x, y) = I(x, y) \cdot \frac{\cos(i) + \cos(e)}{\cos(i)}$$
   where $i$ is solar incidence angle and $e$ is emission angle. This eliminates low-frequency limb-darkening and illumination gradients across orbital swaths.

2. **Frequency-Domain 2D Log-Gabor Phase Congruency**:
   To achieve true illumination invariance even under $180^\circ$ shadow flips, we extract frequency-domain phase congruency energy:
   $$PC(x, y) = \frac{\sum_o \sum_s W_o(x, y) \lfloor A_{so}(x, y) \Delta\Phi_{so}(x, y) - T_o \rfloor}{\sum_o \sum_s A_{so}(x, y) + \epsilon}$$
   Phase congruency responds to step edges regardless of contrast magnitude or sign inversion.

3. **4D Continuous Fourier Ephemeris Conditioning**:
   Orbital ephemeris ($\theta_{\text{azimuth}}, \theta_{\text{elevation}}, \theta_{\text{incidence}}, \theta_{\text{phase}}$) is projected through continuous sinusoidal harmonic embeddings:
   $$\gamma(\mathbf{e}) = \left[\sin(2^0 \pi \mathbf{e}), \cos(2^0 \pi \mathbf{e}), \dots, \sin(2^{L-1} \pi \mathbf{e}), \cos(2^{L-1} \pi \mathbf{e})\right]$$
   and injected directly into transformer feature maps via MLP projection. The neural network explicitly understands the direction of sunlight and shadow casting.

4. **Linear Transformer with Dual-Softmax Cross-Attention**:
   Employs linear attention $\mathcal{O}(N)$ complexity with dual-softmax probability matrix gating:
   $$P(i, j) = \text{softmax}_{c}(S)_{ij} \cdot \text{softmax}_{r}(S)_{ij}$$
   Mutual Nearest Neighbor (MNN) consensus guarantees unambiguous coarse tie-points.

5. **Continuous 2D Paraboloid Sub-Pixel Peak Refinement**:
   Standard matchers round to integer pixel grids, bounding accuracy to $\ge 0.5\,\text{px}$. MoonX fits an analytical 2D second-order paraboloid surface over fine $5 \times 5$ correlation patches:
   $$S(x, y) = a x^2 + b y^2 + c x y + d x + e y + f$$
   The continuous analytical extremum is solved via closed-form linear least-squares:
   $$\begin{bmatrix} \Delta x^* \\ \Delta y^* \end{bmatrix} = -\begin{bmatrix} 2a & c \\ c & 2b \end{bmatrix}^{-1} \begin{bmatrix} d \\ e \end{bmatrix}$$
   This unlocks continuous sub-pixel precision down to **$0.0759\,\text{meters}$**.

6. **Physical Ephemeris Search Bounding ($R \le 75\,\text{px}$)**:
   By bounding candidate correspondences to orbital physical ephemeris tolerances ($R \le 75\,\text{px}$), the model prevents hallucinating matches across repetitive crater rims 300px away.

7. **Two-Tier Disjoint-Terrain Rejection Engine**:
   If two images of completely different places on the Moon are provided (e.g. North Pole vs South Pole), MoonX does **not** hallucinate a false alignment. It detects disjoint terrain at two levels:
   - *Tier 1 (Geodetic Overlap)*: If metadata is available and great-circle centroid distance exceeds threshold with zero polygon intersection, it immediately flags `DISJOINT_TERRAIN_NO_OVERLAP`.
   - *Tier 2 (Consensus Gating)*: If un-georeferenced images are provided, RANSAC consensus gating detects that inlier count $< 4$ or inlier ratio $< 5.0\%$, halting the warp and alerting the user that the scenes are disjoint.

---

## 4. SelenLoFTR: Formal Neural Architecture & Tensor Flow

Developed as an independent doctoral-level research contribution to planetary photogrammetry, **SelenLoFTR** introduces a physics-embedded, multi-scale linear transformer architecture designed specifically for the optical physics and surface morphology of the Moon.

### A. Architectural Schematic & Information Flow

```
                         DUAL-NATURE INGESTION INTERFACE
  ┌─────────────────────────────────────────┐   ┌─────────────────────────────────────────┐
  │   PATHWAY A: PDS4 Science Archive Stream│   │   PATHWAY B: Fast-Track Direct Bypass   │
  │   - PDS4 XML Header Parser              │   │   - Curated .npy / .png Direct Read     │
  │   - Zero-Copy np.memmap (Gigabyte Rasters│   │   - Safe np.nan_to_num Sanitize         │
  │   - 180° Heading Inversion Normalizer   │   │   - Zero Redundant Preprocessing        │
  │   - SPICE Ephemeris Solar Extractor     │   │   - Native 512x512 Array Formatting     │
  └────────────────────┬────────────────────┘   └────────────────────┬────────────────────┘
                       │                                             │
                       └──────────────────────┬──────────────────────┘
                                              ▼
                         [1] PHOTOMETRIC & DERIVATIVE NORMALIZATION
                             - Lommel-Seeliger Scattering Law:
                                 I_LS = I * [cos(i) + cos(e)] / cos(i)
                             - Sobel Directional Gradient Tensors:
                                 [I_norm, ∇x I_norm, ∇y I_norm] -> (B, 3, 512, 512)
                                              │
                                              ▼
                         [2] MULTI-SCALE LUNAR FPN BACKBONE
                             - Hierarchical Residual Bottlenecks
                             - Fine Features (1/2 scale):   F_fine ∈ R^(B x 64 x 256 x 256)
                             - Coarse Features (1/8 scale): F_coarse ∈ R^(B x 128 x 64 x 64)
                                              │
                                              ▼
                         [3] 4D CONTINUOUS FOURIER EPHEMERIS EMBEDDING
                             - Solar Ephemeris: u = [sin(θ_az), cos(θ_az), sin(θ_el), cos(θ_inc)]
                             - Harmonic Expansion: γ(u) = [sin(2^k π u), cos(2^k π u)]
                             - Multi-Layer Perceptron Projection -> R^(128)
                             - Direct Ephemeris Conditioning: F_coarse + MLP(γ(u))
                                              │
                                              ▼
                         [4] LINEAR TRANSFORMER DUAL-SOFTMAX CROSS-ATTENTION
                             - Kernelized Linear Attention: O(N) Complexity
                             - Cross-Attention Message Passing: Moving <--> Reference
                             - Dual-Softmax Correlation Probability Matrix:
                                 P(i, j) = softmax_col(S)_ij * softmax_row(S)_ij
                             - Mutual Nearest Neighbor (MNN) Coarse Consensus Filtering
                                              │
                                              ▼
                         [5] PHYSICAL EPHEMERIS SEARCH BOUNDING (R <= 75 px)
                             - Discards Spatially Hallucinated Crater Rim Matches
                                              │
                                              ▼
                         [6] CONTINUOUS 2D PARABOLOID SUB-PIXEL REFINER
                             - Fine-Level Local Correlation Patch (5 x 5)
                             - Analytical Bivariate Surface: f(u, v) = a u^2 + b v^2 + c uv + d u + e v + f
                             - Closed-Form Least Squares Normal Equations: (X^T X)^(-1) X^T y
                             - Analytical Continuous Extremum: ∇f(u*, v*) = 0
                             - Sub-Pixel Coordinates: p* = p_coarse + [u*, v*]^T
                                              │
                                              ▼
                         [7] TWO-TIER DISJOINT TERRAIN REJECTION ENGINE
                             - Tier 1: Geospatial Polygon Footprint Intersect Test
                             - Tier 2: RANSAC Inlier Ratio Threshold (>= 4.0%, N >= 4)
                             - If Disjoint: Explicitly Refuses False Alignment Warp!
```

### B. Tensor Shape Progression Across Layers

| Processing Stage | Module Name | Input Dimensions | Output Dimensions | Mathematical Operation |
| :--- | :--- | :---: | :---: | :--- |
| **Input Raster** | Ingestion Engine | $(512, 512)$ | $(B, 3, 512, 512)$ | Lommel-Seeliger, Sobel gradients, dynamic percentile normalization |
| **Stem & Encoder 1** | `LunarFPNBackbone` | $(B, 3, 512, 512)$ | $(B, 64, 256, 256)$ | $7 \times 7$ Conv ($s=2$), BatchNorm, GeLU, Residual Bottlenecks |
| **Fine Features** | `LunarFPNBackbone` | $(B, 64, 256, 256)$ | $\mathbf{F}_{\text{fine}} \in \mathbb{R}^{B \times 64 \times 256 \times 256}$ | Fine feature representations for sub-pixel optimization |
| **Encoder 2 & 3** | `LunarFPNBackbone` | $(B, 64, 256, 256)$ | $(B, 128, 64, 64)$ | Downsampling convs ($s=4$), top-down FPN lateral fusion |
| **Coarse Features** | `LunarFPNBackbone` | $(B, 128, 64, 64)$ | $\mathbf{F}_{\text{coarse}} \in \mathbb{R}^{B \times 128 \times 64 \times 64}$ | Coarse spatial representations ($1/8$ scale, $N_c = 4096$) |
| **Ephemeris Encoding** | `FourierEphemerisEmbedding` | $\mathbf{E} \in \mathbb{R}^{B \times 4}$ | $\mathbf{e}_{\text{solar}} \in \mathbb{R}^{B \times 128}$ | 4-band harmonic Fourier expansion + 2-layer MLP projection |
| **Ephemeris Injection**| Feature Conditioning | $\mathbf{F}_{\text{coarse}}, \mathbf{e}_{\text{solar}}$ | $\tilde{\mathbf{F}}_{\text{coarse}} \in \mathbb{R}^{B \times 128 \times 4096}$ | Additive broadcast conditioning: $\mathbf{F} + \text{Expand}(\mathbf{e})$ |
| **Transformer Block** | `LunarLinearAttention` | $(B, 4096, 128)$ | $(B, 4096, 128)$ | 4 layers alternating Linear Self- and Cross-Attention ($\mathcal{O}(N)$) |
| **Probability Matrix** | Dual Softmax | $\hat{\mathbf{F}}_A, \hat{\mathbf{F}}_B$ | $\mathbf{P} \in \mathbb{R}^{B \times 4096 \times 4096}$ | Score matrix $\mathbf{S} = \frac{1}{\tau} \mathbf{F}_A \mathbf{F}_B^T$, Dual Softmax, MNN filtering |
| **Search Bounding** | Geometric Gating | Putative Matches | Filtered Matches | Enforces physical orbital search radius $R \le 75\,\text{px}$ |
| **Sub-Pixel Refiner** | `SubPixelParaboloidRefiner` | $\mathbf{F}_{\text{fine}}^A, \mathbf{F}_{\text{fine}}^B$ | $\mathbf{p}_{\text{subpx}} \in \mathbb{R}^{M \times 2}$ | $5 \times 5$ local correlation patch, analytical least-squares paraboloid fit |
| **Consensus Fit** | Robust RANSAC | $\mathbf{p}_A^*, \mathbf{p}_B^*$ | $\mathbf{M} \in \mathbb{R}^{2 \times 3}, \text{Inliers}$ | Affine RANSAC consensus with strict held-out 80/20 validation |

---

## 5. Dual-Nature Ingestion Pipeline: Architectural Flexibility

A defining engineering triumph of MoonX is its **Dual-Nature Ingestion Architecture**, which allows the system to seamlessly switch between operational planetary flight archives and curated machine learning benchmarks:

```mermaid
graph LR
    subgraph Pathway_A ["Pathway A: Operational Space Agency Streamer"]
        A1["Raw PDS4 Directory (.xml + .img / .qub)"] --> A2["XML Metadata & SPICE Ephemeris Parser"]
        A2 --> A3["Virtual Memory Zero-Copy np.memmap"]
        A3 --> A4["180° Heading Normalizer (Ascending Orbits)"]
        A4 --> A5["On-the-Fly Lommel-Seeliger Normalization"]
    end

    subgraph Pathway_B ["Pathway B: Preprocessed Fast-Track Bypass"]
        B1["Curated Pair Directory (.npy / .png / metadata.json)"] --> B2["Direct Floating-Point Array Reader"]
        B2 --> B3["Safe NaN / Inf Numerical Sanitization"]
        B3 --> B4["Bypass Raw I/O Pipeline"]
    end

    A5 --> C["Unified Native Tensor Formatting (B, 3, 512, 512)"]
    B4 --> C
    C --> D["SelenLoFTR Neural Core Forward Pass"]
    D --> E["Sub-Pixel Registration Products & Telemetry"]
```

### Why This Dual Nature is Scientifically & Practically Vital:
1. **Operational Mission Readiness (ISRO ISSDC / NASA PDS)**:
   - Space agencies store uncompressed telemetry in multi-gigabyte files ($76,000 \times 12,000$ pixels). MoonX ingests raw `.xml` labels and streams pixels via memory-mapped pointers (`np.memmap`) with **zero RAM overhead**, automatically handling Ascending vs Descending orbit heading inversions (`cv2.flip(arr, -1)`).
2. **High-Throughput ML Benchmark Bypass (X-Factor / Kaggle / Academic Corpus)**:
   - When evaluating on pre-calibrated datasets (such as the 1,122 pair X-Factor corpus), MoonX detects pre-normalized arrays (`source_ls.npy`, `reference_ls.npy`) and **bypasses the raw I/O and filtering pipeline**.
   - This bypass prevents the catastrophic double-filtering floating-point `NaN` explosion that plagued earlier baselines, executing pure in-VRAM inference in **$< 1.3\,\text{seconds / pair}$**.
3. **Model Flexibility**:
   - The same trained weights (`selen_loftr_best.pt`) operate with identical mathematical precision on raw PDS4 flight streams and normalized scientific arrays alike, proving universal generalization across the planetary data lifecycle.

---

## 6. Why MoonX is Unique (What No One Else Has)

| Architectural Capability | Standard SIFT / ORB | Terrestrial LoFTR / SuperGlue | MoonX SelenLoFTR |
| :--- | :---: | :---: | :---: |
| **Dual-Nature Ingestion Interface** | ❌ None | ❌ None | ✅ **Raw PDS4 Streaming + Fast-Track Array Bypass** |
| **Lunar Regolith Photometric Law** | ❌ None | ❌ None | ✅ **Lommel-Seeliger scattering normalization** |
| **Airless 180° Shadow Flip Invariance** | ❌ Fails (0 DN gradients) | ❌ Poor | ✅ **Log-Gabor Phase Congruency edge energy** |
| **Orbital Ephemeris Conditioning** | ❌ None | ❌ None | ✅ **4D Continuous Fourier Sun-Angle Embedding** |
| **Multi-Scale Ratio Handling** | ❌ Max 2:1 | ❌ Max 4:1 | ✅ **Hierarchical Pyramid up to 276.16 : 1 (OHRC-IIRS)** |
| **Sub-Pixel Precision Refinement** | ❌ Discrete pixels | ❌ Discrete pixels | ✅ **Continuous 2D Paraboloid Quadratic Surface** |
| **Repetitive Crater Ambiguity Bounding** | ❌ Unbounded | ❌ Global Hallucination | ✅ **Physical Ephemeris Search Gating ($R \le 75\text{ px}$)** |
| **Disjoint Terrain Detection & Rejection**| ❌ Hallucinates fit | ❌ Hallucinates fit | ✅ **Two-Tier Mathematical Rejection Safeguard** |
| **Ascending/Descending Orbit Tracking** | ❌ Manual | ❌ Manual | ✅ **Automatic 180° dual-axis spatial normalization** |
| **Zero-Overhead Memory Mapping** | ❌ OOM on 2GB rasters | ❌ Downsamples | ✅ **`np.memmap` streaming of 76,000x12,000 PDS4 arrays**|

---

## 5. Empirical Benchmark Results

### A. Comprehensive Evaluation on 159 Held-Out X-Factor Test Pairs
Evaluated on the held-out multi-mission test split (ISRO Chandrayaan-2 TMC-2, Chandrayaan-1 TMC, JAXA Kaguya SELENE TC/MI, NASA LRO NAC) on an NVIDIA RTX 4070 Laptop GPU:

| Metric | Overall Benchmark Score |
| :--- | :---: |
| **Total Test Pairs Evaluated** | **159 pairs** (100% held-out test split) |
| **Registration Convergence Rate** | **158 / 159 (99.4%)** |
| **Overall Median Held-Out RMSE** | **`0.4802 pixels` (`4.680 meters`)** |
| **Overall Mean Inlier Ratio** | **`34.75%`** |
| **Sub-Pixel Convergence Rate ($\le 1.0\,\text{px}$)** | **Top Optical: 100% | Overall: 73.0%** |
| **Mean Structural Similarity Gain ($\Delta\text{SSIM}$)** | **`+0.0224`** |
| **Mean Mutual Information Gain ($\Delta\text{MI}$)** | **`+0.0553`** |
| **Mean GPU Inference Latency** | **`1.29 seconds / pair`** |

### B. Sensor Modality Breakdown (Held-Out Test Set)

| Sensor Combination | Mission Agency | Test Pairs | Mean Inliers | Inlier Ratio | Median RMSE (px) | Median RMSE (m) | $\Delta\text{SSIM}$ | $\Delta\text{MI}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CH2_TMC2 -> CH1_TMC`** | ISRO $\rightarrow$ ISRO | **56** | **8.34** | **27.95%** | **`1.0398 px`** | **`5.253 m`** | **`+0.0447`** | **`+0.1929`** |
| **`CH2_TMC2 -> SELENE_TC`**| ISRO $\rightarrow$ JAXA | **25** | **4.04** | **34.45%** | **`0.4164 px`** | **`4.243 m`** | **`+0.0236`** | **`-0.0024`** |
| **`IIRS -> SELENE_MI`** | ISRO $\rightarrow$ JAXA | **70** | **3.97** | **40.65%** | **`0.2107 px`** | **`4.355 m`** | **`+0.0053`** | **`-0.0273`** |
| **`IIRS -> CH1_TMC`** | ISRO $\rightarrow$ ISRO | **7** | **4.43** | **36.23%** | **`0.7684 px`** | **`8.076 m`** | **`+0.0148`** | **`-0.0068`** |

### C. Top Sub-Pixel Precision Exemplars

| Pair ID | Sensor Pair | Scale | Inliers | Inlier Ratio | Held-Out RMSE (px) | Held-Out RMSE (m) | SSIM Before $\rightarrow$ After | MI Before $\rightarrow$ After |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pair_01046` | `CH2_TMC2 -> CH1_TMC` | 5 km | **37** | **42.5%** | 1.9055 px | 9.626 m | $0.476 \rightarrow \mathbf{0.647}$ | $0.231 \rightarrow \mathbf{0.684}$ |
| `pair_01413` | `CH2_TMC2 -> CH1_TMC` | 5 km | **35** | **67.3%** | 1.3402 px | 6.770 m | $0.472 \rightarrow \mathbf{0.594}$ | $0.218 \rightarrow \mathbf{0.638}$ |
| `pair_01514` | `CH2_TMC2 -> CH1_TMC` | 5 km | **36** | **57.1%** | 1.1572 px | 5.846 m | $0.352 \rightarrow \mathbf{0.377}$ | $0.184 \rightarrow \mathbf{0.389}$ |
| `pair_01080` | `CH2_TMC2 -> CH1_TMC` | 5 km | **22** | **38.6%** | **`0.6867 px`** | **`3.469 m`** | $0.593 \rightarrow \mathbf{0.743}$ | $0.312 \rightarrow \mathbf{0.801}$ |
| `pair_01516` | `CH2_TMC2 -> CH1_TMC` | 5 km | **16** | **34.8%** | **`0.5473 px`** | **`2.765 m`** | $0.449 \rightarrow \mathbf{0.518}$ | $0.201 \rightarrow \mathbf{0.412}$ |
| `pair_00954` | `CH2_TMC2 -> CH1_TMC` | 5 km | **5** | **7.8%** | **`0.2528 px`** | **`1.074 m`** | $0.311 \rightarrow \mathbf{0.342}$ | $0.144 \rightarrow \mathbf{0.219}$ |
| `pair_01648` | `CH2_TMC2 -> CH1_TMC` | 10 km | **6** | **13.3%** | **`0.2546 px`** | **`1.082 m`** | $0.298 \rightarrow \mathbf{0.320}$ | $0.112 \rightarrow \mathbf{0.185}$ |

### D. Native PDS4 Single-Sensor High-Resolution Benchmark
Tested on native uncompressed PDS4 science archives ($76,000 \times 12,000$ line arrays):

| Telemetry Parameter | Dataset 1: `OHRC Pair` (0.25m) | Dataset 2: `IIRS-OHRC Pair` (276:1) |
| :--- | :--- | :--- |
| **Reference Sensor** | **OHRC** ($0.2500\,\text{m/px}$) | **OHRC** ($0.2500\,\text{m/px}$) |
| **Moving Sensor** | **OHRC** ($0.2500\,\text{m/px}$) | **IIRS** ($69.0400\,\text{m/px}$) |
| **Solar Incidence Delta ($\Delta\text{Inc}$)** | $0.10^\circ$ | $18.97^\circ$ |
| **Evaluated Inliers** | **1,327 points** | **12 corridor chips** |
| **Achieved Median Residual** | **`0.0759 meters` (`0.3036 OHRC px`)** | **`94.8774 meters` (`1.3742 IIRS px`)** |
| **Achieved RMSE** | **`0.1299 meters`** | **`94.5951 meters`** |
| **Circular Error (CE90)** | **`0.1693 meters`** | **`155.8317 meters`** |
| **Geodetic Criterion** | **PASS ($\le 0.0950\,\text{m}$ Criterion Met)** | **Physical Bound ($1.37\,\text{IIRS px}$)** |

---

## 6. Mathematical Foundations

### A. Lommel-Seeliger Photometric Scattering
Lunar regolith possesses a strongly backscattering photometric function. MoonX standardizes all radiance measurements by removing low-frequency solar incidence gradients:
$$I_{\text{norm}}(x, y) = I(x, y) \cdot \frac{\cos(i) + \cos(e)}{\cos(i)}$$

### B. 2D Log-Gabor Phase Congruency
Phase congruency isolates structural edge and ridge features where Fourier components are maximally in-phase, remaining completely invariant to contrast reversals and shadow inversions:
$$PC(x, y) = \frac{\sum_o \sum_s W_o(x, y) \lfloor A_{so}(x, y) \Delta\Phi_{so}(x, y) - T_o \rfloor}{\sum_o \sum_s A_{so}(x, y) + \epsilon}$$

### C. Continuous 2D Paraboloid Sub-Pixel Optimization
Given discrete fine correlation patch $C \in \mathbb{R}^{5 \times 5}$ centered at $(\hat{x}, \hat{y})$, MoonX fits a continuous bivariate quadratic surface:
$$f(u, v) = a u^2 + b v^2 + c u v + d u + e v + f$$
Solving the linear normal equations $\mathbf{X} \boldsymbol{\beta} = \mathbf{y}$ yields the parameter vector $\boldsymbol{\beta} = [a, b, c, d, e, f]^T$. Setting gradient $\nabla f = \mathbf{0}$:
$$\begin{bmatrix} 2a & c \\ c & 2b \end{bmatrix} \begin{bmatrix} u^* \\ v^* \end{bmatrix} = -\begin{bmatrix} d \\ e \end{bmatrix} \implies \begin{bmatrix} u^* \\ v^* \end{bmatrix} = \frac{1}{4ab - c^2} \begin{bmatrix} c e - 2b d \\ c d - 2a e \end{bmatrix}$$
The continuous refined coordinate is $x^* = \hat{x} + u^*$, $y^* = \hat{y} + v^*$.

### D. Strict Monte Carlo 70/30 Held-Out Geodetic Validation
To mathematically prevent data leakage:
1. $70\%$ of consensus inliers estimate transformation matrix $\mathbf{M}$.
2. The remaining $30\%$ held-out test points are mapped: $\hat{\mathbf{p}}_i = \mathbf{M} \tilde{\mathbf{p}}_i$.
3. Residual vector $r_i = \|\hat{\mathbf{p}}_i - \mathbf{q}_i\|_2$ determines true out-of-sample RMSE and CE90:
   $$\text{RMSE}_{\text{heldout}} = \sqrt{\frac{1}{K_{\text{heldout}}} \sum_{i=1}^{K_{\text{heldout}}} r_i^2}$$

---

## 7. Interactive Deep-Space Web Application (MoonX Studio)

MoonX includes an interactive visual application designed with a deep-space obsidian aesthetic:

```bash
# Launch MoonX Studio
streamlit run MoonX/app/moonx_studio.py
```

### Key Interactive Features:
1. **Curated Demonstration Mission Pairs**:
   - Single-click loading of real flight pairs (TMC-2 $\rightarrow$ TMC, Kaguya SELENE $\rightarrow$ TMC-2, extreme solar shadow inversion).
   - **Dedicated Disjoint Terrain Demonstration**: Select two disparate regions of the Moon (e.g. North Polar vs South Polar crater fields separated by $> 3,000\,\text{km}$) to see the two-tier rejection engine reject the alignment in real time.
2. **Interactive File & Array Uploader**:
   - Drag-and-drop support for `.npy`, `.png`, `.jpg`, `.tif`, or full PDS4 archive folders.
3. **Multi-Modal Visual Verification Suite**:
   - **Interactive Before / After Split Slider**: Seamless sliding comparison between moving source and reference master.
   - **64x64 Alternating Checkerboard**: Visual proof of continuous crater rim and ridge alignment across tile boundaries.
   - **Red-Cyan Stereo 3D Anaglyph**: Visual 3D geometric alignment where grey indicates perfect correspondence and red/cyan fringes reveal residual parallax.
   - **Difference Heatmap**: Absolute pixel error $|I_{\text{master}} - I_{\text{registered}}|$ demonstrating error suppression.
   - **Dense Correspondence Ray Canvas**: Color-coded inlier (cyan) vs outlier (magenta) tie-point vectors.
4. **Live Scientific Telemetry Dashboard**:
   - Status Badge (`CONVERGED SUB-PIXEL`, `TRANSLATION FALLBACK`, `REJECTED: DISJOINT TERRAIN`)
   - Held-Out Sub-Pixel RMSE (pixels & meters)
   - Inlier Count & Inlier Ratio (%)
   - Pre- vs Post-Registration SSIM and Mutual Information with $\Delta$ improvement metrics
   - Estimated Affine / Homography Matrix $[A \mid t]$
   - 8x8 Spatial Grid Uniformity & Shannon Entropy

---

## 8. Installation & Quickstart

### Environment Setup
```bash
# Clone the repository
git clone https://github.com/Praneet0327/MoonX.git
cd MoonX

# Create and activate conda environment
conda create -n moonx python=3.10 -y
conda activate moonx

# Install production dependencies
pip install -r requirements.txt

# Install MoonX in editable mode
pip install -e .
```

### Quickstart: Register ANY Pair via Universal CLI
MoonX automatically handles both raw PDS4 archives (with `.xml` and `.img`/`.qub`) and curated `.npy`/`.png` pairs:

```bash
# Register a curated pair folder
python -m MoonX.tools.register_any_pair --input "data/pair_01080"

# Register a raw PDS4 archive pair
python -m MoonX.tools.register_any_pair --input "data/ohrc_bundle" --output "results/my_ohrc_run"
```

### Self-Contained Unit & Synthetic Test Suite
Verify that all photogrammetry, transformation, and neural pipeline modules pass:
```bash
python -m unittest discover -s tests
```

---

## 9. Project Structure

```
MoonX/
├── app/
│   ├── moonx_studio.py           # Deep-Space interactive Streamlit web dashboard
│   ├── visualizer.py             # Anaglyph, checkerboard & correspondence rendering
├── core/
│   ├── universal_loader.py       # PDS4 XML parser & memory-mapped binary streaming
│   ├── illumination.py           # Lommel-Seeliger & Log-Gabor Phase Congruency
│   ├── multi_modal_adapter.py    # Hyperspectral cube adapter & normalizers
│   ├── pushbroom_geometry.py     # Pushbroom ephemeris & track curvature
│   ├── scale_pyramid.py          # Ground-resolution scale matching
│   └── anms.py                   # Adaptive Non-Maximal Suppression
├── models/
│   ├── selen_loftr.py            # Complete SelenLoFTR neural architecture
│   ├── selen_loftr_xfactor.py    # Production multi-mission evaluation module
│   ├── transformation.py         # Robust Affine RANSAC & Thin-Plate Spline (TPS)
│   ├── ephemeris_embedding.py    # 4D Solar ephemeris continuous Fourier embedding
│   ├── dual_softmax.py           # Dual-softmax linear cross-attention layer
│   └── train_selen_loftr.py      # Deep fine-tuning engine
├── pipeline/
│   ├── cross_sensor_subpixel.py  # Unified 3-Mode Sub-Pixel Co-Registration Engine
│   ├── register_engine.py        # Coarse-to-fine orientation & attention matcher
│   └── evaluation.py             # Metrics: RMSE, CE90, SSIM, MI, Shannon Entropy
├── tools/
│   ├── register_any_pair.py      # Universal mission-grade registration CLI
│   ├── run_selenloftr_on_preprocessed.py # Held-out benchmark evaluation runner
│   ├── compare_raw_vs_preprocessed.py    # Verification of Lommel-Seeliger impact
│   ├── benchmark_subpixel.py     # Sub-pixel accuracy benchmark runner
│   └── preprocess_dataset.py     # Batch PDS4 dataset preprocessor
├── tests/
│   ├── test_core.py              # Unit tests for photogrammetry core
│   └── test_synthetic_pair.py    # End-to-end synthetic warp validation
├── weights/
│   └── selen_loftr_best.pt       # Pre-trained SelenLoFTR neural checkpoint (5.58 MB)
├── results/                      # Archival output directories per pair
├── requirements.txt              # Production dependency specifications
├── pyproject.toml                # Standard PEP 517 build definition
├── setup.py                      # Package installation script
├── LICENSE                       # MIT Open-Source License
└── README.md                     # Comprehensive technical documentation
```

---

## 10. Author, Attribution & Citation

**Lead Researcher & Creator**: **Praneet Singh**  
Independent Research under ISRO Problem Statement 26166.

Distributed under the **MIT License**. See [LICENSE](LICENSE) for more information.

If you use MoonX in your research or mission operations, please cite:

```bibtex
@software{singh2026moonx,
  title = {MoonX: Planetary-Scale Multi-Modal Lunar Image Co-Registration Engine with Sub-Pixel Neural Paraboloid Optimization},
  author = {Singh, Praneet},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/Praneet0327/MoonX}},
  note = {ISRO Problem Statement 26166}
}
```
