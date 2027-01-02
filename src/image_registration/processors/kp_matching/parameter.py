from __future__ import annotations

from dataclasses import dataclass, field

from image_keypoint import (
    DetectionMethod,
    DetectionMethodConfig,
    MatchingParameters,
)

from ...parameter import ImageRegistrationParameters

DEFAULT_DETECTION_METHOD: DetectionMethod = DetectionMethod.SIFT


@dataclass
class KPMatchingRegistrationParameters(ImageRegistrationParameters):
    """
    Parameters for keypoint-matching image registration.

    Attributes
    ----------
    transform_type : PerspectiveTransformationMethod
        Type of transformation to apply.
    ransac_th : float
        RANSAC threshold for outlier rejection.
    kp_matching_parameters : MatchingParameters
        Keypoint matcher parameters. Their ``descriptor_kind`` must be the one the
        detector computes.
    kp_detection_parameters : DetectionMethodConfig
        Keypoint detection method used during preprocessing, and its parameters.
    """

    kp_matching_parameters: MatchingParameters = field(
        default_factory=lambda: MatchingParameters(
            descriptor_kind=DEFAULT_DETECTION_METHOD.descriptor_kind,
        ),
    )
    kp_detection_parameters: DetectionMethodConfig = field(
        default_factory=lambda: DetectionMethodConfig(DEFAULT_DETECTION_METHOD),
    )
