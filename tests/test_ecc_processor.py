from __future__ import annotations

import numpy as np
import pytest
from projective import PerspectiveTransformationMethod, register_perspective_matrix

from image_registration import UInt8Image
from image_registration.ecc import ECCParameters, ECCProcessor
from tests.helpers import assert_affine_matrix_close


def test_ecc_processor_returns_identity_on_non_convergence() -> None:
    """ECC should return an identity matrix when optimization does not converge."""
    blank_image = np.zeros((64, 64), dtype=np.uint8)
    processor = ECCProcessor(
        params=ECCParameters(
            transform_type=PerspectiveTransformationMethod.AFFINE,
            max_iter=1,
            eps=1e-12,
        ),
    )

    motion_matrix, ecc_result = processor.run(blank_image, blank_image)

    expected_identity = register_perspective_matrix(
        matrix=None,
        transform_type=PerspectiveTransformationMethod.AFFINE,
    )
    np.testing.assert_allclose(motion_matrix.value, expected_identity.value, atol=1e-6)
    assert ecc_result.is_converged is False
    assert ecc_result.correlation_coefficient == 0.0


def test_ecc_processor_rejects_invalid_scale_factor(
    image_size: tuple[int, int],
) -> None:
    """ECC rescaling should fail fast when scale_factor yields invalid dimensions."""
    height, width = image_size
    image = np.zeros((height, width), dtype=np.uint8)
    processor = ECCProcessor(
        params=ECCParameters(
            transform_type=PerspectiveTransformationMethod.AFFINE,
            scale_factor=0.001,
        ),
    )

    with pytest.raises(ValueError):
        _ = processor.run(image, image)


def test_ecc_processor_reuses_previous_matrix_without_modifying_it(
    source_image: UInt8Image,
    target_image: UInt8Image,
) -> None:
    """ECC should start from a float32 previous result without writing into it."""
    processor = ECCProcessor(
        params=ECCParameters(transform_type=PerspectiveTransformationMethod.AFFINE),
    )
    first_matrix, _ = processor.run(source_image, target_image)
    assert first_matrix.value.dtype == np.float32
    first_value = first_matrix.value.copy()

    second_matrix, ecc_result = processor.run(
        source_image,
        target_image,
        previous_motion_matrix=first_matrix,
    )

    np.testing.assert_array_equal(first_matrix.value, first_value)
    assert ecc_result.is_converged
    assert second_matrix is not first_matrix


@pytest.mark.parametrize("is_started_from_result", [False, True])
def test_ecc_processor_returns_original_coordinates_when_scaled(
    source_image: UInt8Image,
    target_image: UInt8Image,
    affine_transform: np.ndarray,
    is_started_from_result: bool,
) -> None:
    """A scaled run should take and return matrices of the original resolution."""
    processor = ECCProcessor(
        params=ECCParameters(
            transform_type=PerspectiveTransformationMethod.AFFINE,
            scale_factor=0.5,
            # One step is enough from the right start, and far too few from the identity.
            max_iter=1 if is_started_from_result else 200,
        ),
    )
    start = register_perspective_matrix(
        matrix=affine_transform,
        transform_type=PerspectiveTransformationMethod.AFFINE,
    )
    motion_matrix, _ = processor.run(
        source_image,
        target_image,
        previous_motion_matrix=start if is_started_from_result else None,
    )
    np.testing.assert_allclose(
        motion_matrix.value[:, :2], affine_transform[:, :2], atol=0.01
    )
    assert_affine_matrix_close(motion_matrix, affine_transform, tolerance=0.6)


def test_ecc_processor_scales_the_mask_with_the_images(
    source_image: UInt8Image,
    image_size: tuple[int, int],
) -> None:
    """A mask should select the same region at every scale."""
    target = source_image.copy()
    middle = image_size[1] // 2
    target[:, middle:] = np.roll(source_image[:, middle:], 6, axis=0)
    mask = np.zeros_like(source_image)
    mask[:, : middle - 20] = 255
    processor = ECCProcessor(
        params=ECCParameters(
            transform_type=PerspectiveTransformationMethod.AFFINE, scale_factor=0.5
        ),
    )
    motion_matrix, _ = processor.run(source_image, target, mask=mask)
    assert_affine_matrix_close(motion_matrix, np.eye(2, 3), tolerance=0.1)

    with pytest.raises(ValueError, match="mask must be a 2D array"):
        _ = processor.run(source_image, target, mask=np.dstack([mask, mask]))


@pytest.mark.parametrize("shape", [(64, 1), (1, 64)])
def test_ecc_processor_refuses_to_shrink_a_side_to_nothing(
    shape: tuple[int, int],
) -> None:
    """Both sides must keep at least one pixel after scaling."""
    image = np.zeros(shape, dtype=np.uint8)
    processor = ECCProcessor(params=ECCParameters(scale_factor=0.5))
    with pytest.raises(ValueError, match="produces invalid size"):
        _ = processor.run(image, image)
