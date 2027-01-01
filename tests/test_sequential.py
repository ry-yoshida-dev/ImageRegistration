from __future__ import annotations

from typing import cast

import cv2
import numpy as np
import pytest
from projective import PerspectiveTransformationMethod

from image_registration import (
    ECCRegistrationParameters,
    KPMatchingRegistrationParameters,
    LucasKanadeRegistrationParameters,
    RegistrationMethod,
    RegistrationMethodParameters,
    SequentialImageRegistrator,
    UInt8Image,
)
from tests.helpers import assert_affine_matrix_close

AFFINE: PerspectiveTransformationMethod = PerspectiveTransformationMethod.AFFINE


def test_sequential_update_advances_reference_frame(
    source_image: UInt8Image,
    target_image: UInt8Image,
    affine_transform: np.ndarray,
) -> None:
    """Sequential registration should return a motion matrix and advance state."""
    registration_params = LucasKanadeRegistrationParameters(
        transform_type=PerspectiveTransformationMethod.AFFINE,
    )
    sequential = SequentialImageRegistrator(
        method=RegistrationMethod.LK_OPTICAL_FLOW,
        previous_image=source_image,
        registration_params=registration_params,
    )

    motion_matrix, _ = sequential.update(target_image)
    assert_affine_matrix_close(motion_matrix, affine_transform, tolerance=0.5)
    np.testing.assert_array_equal(
        sequential.previous_data.image,
        sequential.normal_registrator.preprocess(target_image).image,
    )


def test_register_image_replaces_reference_without_motion_estimation(
    source_image: UInt8Image,
    target_image: UInt8Image,
) -> None:
    """register_image should replace the reference frame without estimation."""
    registration_params = LucasKanadeRegistrationParameters(
        transform_type=PerspectiveTransformationMethod.AFFINE,
    )
    sequential = SequentialImageRegistrator(
        method=RegistrationMethod.LK_OPTICAL_FLOW,
        previous_image=source_image,
        registration_params=registration_params,
    )
    _ = sequential.update(target_image)

    new_reference = cast(UInt8Image, cv2.GaussianBlur(target_image, (5, 5), 0))
    sequential.register_image(new_reference)

    expected_data = sequential.normal_registrator.preprocess(new_reference)
    np.testing.assert_array_equal(
        sequential.previous_data.image,
        expected_data.image,
    )


@pytest.mark.parametrize(
    ("method", "registration_params"),
    [
        (RegistrationMethod.ECC, ECCRegistrationParameters(transform_type=AFFINE)),
        (
            RegistrationMethod.KP_MATCHING,
            KPMatchingRegistrationParameters(transform_type=AFFINE),
        ),
        (
            RegistrationMethod.LK_OPTICAL_FLOW,
            LucasKanadeRegistrationParameters(transform_type=AFFINE),
        ),
    ],
    ids=["ecc", "kp_matching", "lucas_kanade"],
)
def test_each_update_measures_the_motion_since_the_previous_frame(
    source_image: UInt8Image,
    method: RegistrationMethod,
    registration_params: RegistrationMethodParameters,
) -> None:
    """Every matrix should lead from one frame to the next, not from the first frame."""
    sequential = SequentialImageRegistrator(
        method=method,
        previous_image=source_image,
        registration_params=registration_params,
    )
    positions = [(3, 1), (5, -1), (4, -4)]
    steps = [(3, 1), (2, -2), (-1, -3)]
    for (x, y), (step_x, step_y) in zip(positions, steps, strict=True):
        frame = np.roll(source_image, (y, x), axis=(0, 1))
        motion_matrix, _ = sequential.update(frame)
        expected = np.array([[1.0, 0.0, step_x], [0.0, 1.0, step_y]])
        assert_affine_matrix_close(motion_matrix, expected, tolerance=0.5)
        assert sequential.previous_motion_matrix is motion_matrix


def test_register_image_is_the_source_of_the_next_update(
    source_image: UInt8Image,
) -> None:
    """A frame taken without estimation should still be the next reference."""
    sequential = SequentialImageRegistrator(
        method=RegistrationMethod.LK_OPTICAL_FLOW,
        previous_image=source_image,
        registration_params=LucasKanadeRegistrationParameters(transform_type=AFFINE),
    )
    sequential.register_image(np.roll(source_image, 5, axis=1))
    motion_matrix, _ = sequential.update(np.roll(source_image, 7, axis=1))
    expected = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]])
    assert_affine_matrix_close(motion_matrix, expected, tolerance=0.5)
