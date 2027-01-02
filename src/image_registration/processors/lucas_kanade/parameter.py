from __future__ import annotations

from dataclasses import dataclass, field

from image_keypoint import (
    DetectionMethod,
    DetectionMethodConfig,
    SparseFlowParameters,
)

from ...parameter import ImageRegistrationParameters


@dataclass
class LucasKanadeRegistrationParameters(ImageRegistrationParameters):
    """
    Parameters for Lucas-Kanade optical flow registration.

    Attributes
    ----------
    transform_type : PerspectiveTransformationMethod
        Type of transformation to apply.
    ransac_th : float
        RANSAC threshold for outlier rejection.
    optical_flow_parameters : SparseFlowParameters
        Sparse optical flow parameters. Their ``detection`` is the detection method of
        the tracked keypoints.
    """

    optical_flow_parameters: SparseFlowParameters = field(
        default_factory=lambda: SparseFlowParameters(
            detection=DetectionMethodConfig(
                DetectionMethod.SHI_TOMASI, {"max_keypoints": 1000}
            )
        )
    )
