"""
MoonX Models Subsystem:
Lunar Geo-LoFTR, Solar Ephemeris Embeddings, Dual-Softmax Sub-Pixel Matcher,
and 6-Parameter Affine + B-Spline Transformation Estimator.
"""

from .ephemeris_embedding import FourierEphemerisEmbedding
from .dual_softmax import DualSoftmaxMatcher, SubPixelSoftArgmax
from .geo_loftr_lunar import LunarGeoLoFTR
from .transformation import (
    RobustAffineEstimator,
    ThinPlateSplineWarp,
    BSplineDeformationField,
    evaluate_held_out_registration,
    warp_image_affine,
)

__all__ = [
    "FourierEphemerisEmbedding",
    "DualSoftmaxMatcher",
    "SubPixelSoftArgmax",
    "LunarGeoLoFTR",
    "RobustAffineEstimator",
    "ThinPlateSplineWarp",
    "BSplineDeformationField",
    "evaluate_held_out_registration",
    "warp_image_affine",
]
