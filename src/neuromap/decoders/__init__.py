"""Pluggable BCI decoders registry for Neuromap."""

from .base import (
    BaseBCIDecoder,
    PredictionResult,
    compute_calibration_metrics,
    compute_rest_fpr_per_min,
    compute_wolpaw_itr,
    create_decoder,
    extract_mi_epochs,
    list_decoders,
    load_decoder,
    register_decoder,
)
from .fbcsp import DEFAULT_FBCSP_BANDS, FBCSPDecoder
from .riemannian import (
    EuclideanAligner,
    RiemannianTSDecoder,
    RiemannianTangentSpace,
    compute_trial_covariances,
)

__all__ = [
    "BaseBCIDecoder",
    "DEFAULT_FBCSP_BANDS",
    "EuclideanAligner",
    "FBCSPDecoder",
    "PredictionResult",
    "RiemannianTSDecoder",
    "RiemannianTangentSpace",
    "compute_calibration_metrics",
    "compute_rest_fpr_per_min",
    "compute_trial_covariances",
    "compute_wolpaw_itr",
    "create_decoder",
    "extract_mi_epochs",
    "list_decoders",
    "load_decoder",
    "register_decoder",
]
