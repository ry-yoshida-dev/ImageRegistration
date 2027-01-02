from __future__ import annotations

import pytest
from image_keypoint import (
    DescriptorKind,
    DetectionMethod,
    DetectionMethodConfig,
    MatchingParameters,
)

from image_registration import (
    ImageRegistrationParameters,
    RegistrationMethod,
    UInt8Image,
)
from image_registration.ecc import ECCParameters
from image_registration.processors import KPMatchingRegistrationParameters


def test_image_registration_parameters_rejects_non_positive_ransac_threshold() -> None:
    """RANSAC threshold validation should fail fast for non-positive values."""
    with pytest.raises(ValueError, match="RANSAC threshold must be greater than 0"):
        _ = ImageRegistrationParameters(ransac_th=0.0)


def test_ecc_parameters_reject_non_positive_scale_factor() -> None:
    """ECC scale factor validation should fail fast for non-positive values."""
    with pytest.raises(ValueError, match="scale_factor must be a positive number"):
        _ = ECCParameters(scale_factor=0.0)


def test_kp_matching_refuses_descriptors_of_another_kind(
    source_image: UInt8Image,
) -> None:
    """The matcher must be configured for the descriptors the detector computes."""
    registrator = RegistrationMethod.KP_MATCHING.build_registrator(
        source_image=source_image,
        registration_params=KPMatchingRegistrationParameters(
            kp_matching_parameters=MatchingParameters(
                descriptor_kind=DescriptorKind.FLOAT
            ),
            kp_detection_parameters=DetectionMethodConfig(DetectionMethod.ORB),
        ),
    )
    with pytest.raises(ValueError, match="configured for"):
        _ = registrator.run_registration_pipeline(source_image)
