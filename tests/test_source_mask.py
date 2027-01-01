from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray
from projective import PerspectiveTransformationMethod

from image_registration import (
    ECCRegistrationParameters,
    FarnebackRegistrationParameters,
    KPMatchingRegistrationParameters,
    LucasKanadeRegistrationParameters,
    RegistrationMethod,
    RegistrationMethodParameters,
    UInt8Image,
    UInt8Mask,
)
from tests.helpers import assert_affine_matrix_close

AFFINE: PerspectiveTransformationMethod = PerspectiveTransformationMethod.AFFINE
STILL: NDArray[np.float64] = np.eye(2, 3)
MOVED_DOWN: NDArray[np.float64] = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 4.0]])


@pytest.fixture
def half_moved_image(
    source_image: UInt8Image, image_size: tuple[int, int]
) -> UInt8Image:
    """Return the source image whose right half moved down by 4 pixels."""
    image = source_image.copy()
    middle = image_size[1] // 2
    image[:, middle:] = np.roll(source_image[:, middle:], 4, axis=0)
    return image


@pytest.mark.parametrize(
    ("method", "registration_params"),
    [
        (
            RegistrationMethod.KP_MATCHING,
            KPMatchingRegistrationParameters(transform_type=AFFINE, ransac_th=1.0),
        ),
        (
            RegistrationMethod.FARNEBACK_OPTICAL_FLOW,
            FarnebackRegistrationParameters(transform_type=AFFINE, ransac_th=1.0),
        ),
        (
            RegistrationMethod.LK_OPTICAL_FLOW,
            LucasKanadeRegistrationParameters(transform_type=AFFINE, ransac_th=1.0),
        ),
    ],
)
@pytest.mark.parametrize(("is_right", "expected"), [(False, STILL), (True, MOVED_DOWN)])
def test_source_mask_selects_the_motion(
    source_image: UInt8Image,
    image_size: tuple[int, int],
    half_moved_image: UInt8Image,
    method: RegistrationMethod,
    registration_params: RegistrationMethodParameters,
    is_right: bool,
    expected: NDArray[np.float64],
) -> None:
    """Keypoint methods should follow the part of the source image the mask allows."""
    mask: UInt8Mask = np.zeros_like(source_image)
    middle = image_size[1] // 2
    # Keeps clear of the seam, where features belong to neither motion.
    mask[:, middle + 20 :] = 255 if is_right else 0
    mask[:, : middle - 20] = 0 if is_right else 255

    registrator = method.build_registrator(
        source_image=source_image,
        registration_params=registration_params,
        source_mask=mask,
    )
    motion_matrix, _ = registrator.run_registration_pipeline(half_moved_image)

    assert np.allclose(motion_matrix.value[:, :2], expected[:, :2], atol=0.02)
    center = np.array([240.0 if is_right else 80.0, 120.0, 1.0])
    assert np.allclose(motion_matrix.value @ center, expected @ center, atol=0.5)


def test_ecc_uses_the_masks_of_both_images(
    source_image: UInt8Image, image_size: tuple[int, int], half_moved_image: UInt8Image
) -> None:
    """ECC should align only the region that both masks allow."""
    mask: UInt8Mask = np.zeros_like(source_image)
    mask[:, : image_size[1] // 2 - 20] = 255
    registrator = RegistrationMethod.ECC.build_registrator(
        source_image=source_image,
        registration_params=ECCRegistrationParameters(transform_type=AFFINE),
        source_mask=np.full_like(source_image, 255),
    )
    motion_matrix, _ = registrator.run_registration_pipeline(
        half_moved_image, target_mask=mask
    )
    assert_affine_matrix_close(motion_matrix, STILL, tolerance=0.05)


@pytest.mark.parametrize("is_source_masked", [True, False])
def test_ecc_uses_the_mask_of_one_image_alone(
    source_image: UInt8Image,
    image_size: tuple[int, int],
    half_moved_image: UInt8Image,
    is_source_masked: bool,
) -> None:
    """An image without a mask should be allowed everywhere."""
    mask: UInt8Mask = np.zeros_like(source_image)
    mask[:, : image_size[1] // 2 - 20] = 255
    registrator = RegistrationMethod.ECC.build_registrator(
        source_image=source_image,
        registration_params=ECCRegistrationParameters(transform_type=AFFINE),
        source_mask=mask if is_source_masked else None,
    )
    motion_matrix, _ = registrator.run_registration_pipeline(
        half_moved_image, target_mask=None if is_source_masked else mask
    )
    assert_affine_matrix_close(motion_matrix, STILL, tolerance=0.05)


@pytest.mark.parametrize(
    ("method", "registration_params"),
    [
        (RegistrationMethod.ECC, ECCRegistrationParameters()),
        (RegistrationMethod.KP_MATCHING, KPMatchingRegistrationParameters()),
        (RegistrationMethod.FARNEBACK_OPTICAL_FLOW, FarnebackRegistrationParameters()),
        (RegistrationMethod.LK_OPTICAL_FLOW, LucasKanadeRegistrationParameters()),
    ],
)
def test_masks_combine_to_the_pixels_every_given_mask_allows(
    source_image: UInt8Image,
    method: RegistrationMethod,
    registration_params: RegistrationMethodParameters,
) -> None:
    """A missing mask should not restrict the other one."""
    registrator = method.build_registrator(
        source_image=source_image,
        registration_params=registration_params,
    )
    left: UInt8Mask = np.array([[255, 255, 0, 0]], dtype=np.uint8)
    inner: UInt8Mask = np.array([[0, 255, 255, 0]], dtype=np.uint8)
    combine = registrator.create_combined_mask
    assert combine(None, None) is None
    np.testing.assert_array_equal(combine(left, None), left)
    np.testing.assert_array_equal(combine(None, inner), inner)
    np.testing.assert_array_equal(combine(left, inner), [[0, 255, 0, 0]])


@pytest.mark.parametrize(
    ("method", "registration_params"),
    [
        (RegistrationMethod.FARNEBACK_OPTICAL_FLOW, FarnebackRegistrationParameters()),
        (RegistrationMethod.LK_OPTICAL_FLOW, LucasKanadeRegistrationParameters()),
    ],
)
def test_flow_methods_refuse_a_source_without_keypoints(
    source_image: UInt8Image,
    method: RegistrationMethod,
    registration_params: RegistrationMethodParameters,
) -> None:
    """A featureless source image gives no points to follow."""
    registrator = method.build_registrator(
        source_image=np.zeros_like(source_image),
        registration_params=registration_params,
    )
    with pytest.raises(ValueError, match="No keypoints were detected"):
        _ = registrator.run_registration_pipeline(source_image)
