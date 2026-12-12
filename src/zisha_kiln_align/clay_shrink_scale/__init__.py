"""Public exports for clay_shrink_scale."""

from .contracts import (
    FEATURE_COUNT,
    FEATURE_NAMES,
    ClayScaleBucket,
    ClayScaleConfig,
    ClayScaleSnapshot,
    FeatureBucketStats,
    NormalizedSample,
)
from .service import ClayShrinkScaleService

__all__ = [
    "ClayScaleBucket",
    "ClayScaleConfig",
    "ClayScaleSnapshot",
    "ClayShrinkScaleService",
    "FEATURE_COUNT",
    "FEATURE_NAMES",
    "FeatureBucketStats",
    "NormalizedSample",
]
