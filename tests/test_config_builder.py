from __future__ import annotations

import numpy as np
import pytest
from image_keypoint import DescriptorKind, DetectionMethod, DetectionMethodConfig
from omegaconf import OmegaConf
from projective import PerspectiveTransformationMethod

from image_registration import (
    FarnebackRegistrationParameters,
    KPMatchingRegistrationParameters,
    LucasKanadeRegistrationParameters,
    RegistrationMethod,
    UInt8Image,
)
from image_registration.config import RegistratorBuilder
from image_registration.ecc import ECCResult
from image_registration.processors import ECCRegistrator
from tests.helpers import assert_affine_matrix_close

AFFINE_TRANSFORM_TYPE = PerspectiveTransformationMethod.AFFINE


def test_registrator_builder_builds_ecc_from_config(
    source_image: UInt8Image,
    target_image: UInt8Image,
    affine_transform: np.ndarray,
) -> None:
    """RegistratorBuilder should deserialize ECC parameters and build a registrator."""
    cfg = OmegaConf.create(
        {
            "method": RegistrationMethod.ECC.value,
            "ECC": {
                "transform_type": AFFINE_TRANSFORM_TYPE.value,
                "ecc_parameters": {
                    "transform_type": AFFINE_TRANSFORM_TYPE.value,
                },
            },
        }
    )

    registrator = RegistratorBuilder.from_config(cfg).build(source_image=source_image)

    assert isinstance(registrator, ECCRegistrator)
    motion_matrix, detail_result = registrator.run_registration_pipeline(target_image)
    assert_affine_matrix_close(motion_matrix, affine_transform, tolerance=0.05)
    assert isinstance(detail_result, ECCResult)
    assert detail_result.is_converged is True


def test_registrator_builder_uses_defaults_for_missing_method_section(
    source_image: UInt8Image,
) -> None:
    """Missing method sections should fall back to dataclass defaults."""
    cfg = OmegaConf.create({"method": RegistrationMethod.ECC.value})

    registrator = RegistratorBuilder.from_config(cfg).build(source_image=source_image)

    assert isinstance(registrator, ECCRegistrator)
    assert (
        registrator.params.transform_type == PerspectiveTransformationMethod.HOMOGRAPHY
    )


def test_registrator_builder_raises_when_method_key_is_missing() -> None:
    """The builder should fail fast when the method key is absent."""
    cfg = OmegaConf.create({})

    with pytest.raises(KeyError, match="Configuration key"):
        _ = RegistratorBuilder.from_config(cfg).resolve_method()


def test_registrator_builder_reads_every_keypoint_method() -> None:
    """Detection, matching and flow settings should be read from their sections."""
    cfg = OmegaConf.create(
        {
            "method": "KPMatching",
            "KPMatching": {
                "ransac_th": 2.0,
                "kp_detection_parameters": {
                    "method": "ORB",
                    "parameters": {"feature_count": 300},
                },
                "kp_matching_parameters": {"descriptor_kind": "binary"},
            },
            "Farneback": {
                "optical_flow_parameters": {"window_size": 21},
                "kp_detection_parameters": {"method": "FAST"},
            },
            "LucasKanade": {
                "optical_flow_parameters": {
                    "window_size": 31,
                    "detection": {"method": "ORB"},
                },
            },
        }
    )
    builder = RegistratorBuilder.from_config(cfg)

    matching = builder.build_registration_params()
    assert isinstance(matching, KPMatchingRegistrationParameters)
    assert matching.ransac_th == 2.0
    assert matching.kp_detection_parameters == DetectionMethodConfig(
        DetectionMethod.ORB, {"feature_count": 300}
    )
    assert matching.kp_matching_parameters.descriptor_kind is DescriptorKind.BINARY

    farneback = builder.build_registration_params(
        RegistrationMethod.FARNEBACK_OPTICAL_FLOW
    )
    assert isinstance(farneback, FarnebackRegistrationParameters)
    assert farneback.optical_flow_parameters.window_size == 21
    assert farneback.kp_detection_parameters.method is DetectionMethod.FAST

    lucas_kanade = builder.build_registration_params(RegistrationMethod.LK_OPTICAL_FLOW)
    assert isinstance(lucas_kanade, LucasKanadeRegistrationParameters)
    assert lucas_kanade.optical_flow_parameters.window_size == 31
    assert lucas_kanade.optical_flow_parameters.detection.method is DetectionMethod.ORB


def test_registrator_builder_refuses_a_method_that_is_not_text() -> None:
    """The method must be written by name."""
    builder = RegistratorBuilder.from_config(OmegaConf.create({"method": 3}))
    with pytest.raises(ValueError, match="must be a string, got int"):
        _ = builder.resolve_method()


@pytest.mark.parametrize("method", list(RegistrationMethod))
def test_registrator_builder_builds_every_method(
    method: RegistrationMethod, source_image: UInt8Image
) -> None:
    """Each method should read its own section and align an image with itself."""
    cfg = OmegaConf.create(
        {
            "method": method.value,
            method.value: {
                "transform_type": AFFINE_TRANSFORM_TYPE.value,
                "ransac_th": 1.5,
            },
        }
    )
    registrator = RegistratorBuilder.from_config(cfg).build(source_image=source_image)
    assert registrator.params.ransac_th == 1.5
    motion_matrix, _ = registrator.run_registration_pipeline(source_image)
    assert_affine_matrix_close(motion_matrix, np.eye(2, 3), tolerance=0.05)
