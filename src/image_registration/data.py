from __future__ import annotations

from dataclasses import dataclass
from typing import override

from image_keypoint import DetectionResult

from .types import UInt8Image, UInt8Mask


@dataclass
class RegistratorPreprocessedData:
    """
    Preprocessed image data used during registration.

    Attributes
    ----------
    image : UInt8Image
        Grayscale image in original image coordinates.
    detection_result : DetectionResult | None
        Keypoints in original image coordinates and their descriptors, or ``None`` when
        the method detects no keypoints.
    mask : UInt8Mask | None
        Optional mask aligned with ``image``.
    """

    image: UInt8Image
    detection_result: DetectionResult | None = None
    mask: UInt8Mask | None = None

    @override
    def __str__(self) -> str:
        mask_shape: str = str(self.mask.shape) if self.mask is not None else "None"
        return (
            "RegistratorPreprocessedData("
            + f"image.shape={self.image.shape}, "
            + f"detection_result={self.detection_result}, "
            + f"mask.shape={mask_shape})"
        )
