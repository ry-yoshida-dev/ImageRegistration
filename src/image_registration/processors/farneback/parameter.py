from __future__ import annotations

from dataclasses import dataclass, field

from image_keypoint import (
    DetectionMethod,
    DetectionMethodConfig,
    FarnebackParameters,
)

from ...parameter import ImageRegistrationParameters


@dataclass
class FarnebackRegistrationParameters(ImageRegistrationParameters):
    """
    Parameters for Farneback optical flow registration.

    Attributes
    ----------
    transform_type : PerspectiveTransformationMethod
        Type of transformation to apply.
    ransac_th : float
        RANSAC threshold for outlier rejection.
    optical_flow_parameters : FarnebackParameters
        Farneback dense optical flow parameters.
    kp_detection_parameters : DetectionMethodConfig
        Detection method of the keypoints at which the flow is read, and its parameters.
    """

    optical_flow_parameters: FarnebackParameters = field(
        default_factory=FarnebackParameters
    )
    kp_detection_parameters: DetectionMethodConfig = field(
        default_factory=lambda: DetectionMethodConfig(
            DetectionMethod.SHI_TOMASI, {"max_keypoints": 1000}
        )
    )
