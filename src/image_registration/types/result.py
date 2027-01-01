"""Registration detail result type aliases."""

from __future__ import annotations

from image_keypoint import DenseFlowResult, MatchedDetections, SparseFlowResult

from ..ecc.result import ECCResult

type RegistrationDetailResult = (
    MatchedDetections | DenseFlowResult | SparseFlowResult | ECCResult
)
"""Method-specific registration detail returned with a motion matrix."""
