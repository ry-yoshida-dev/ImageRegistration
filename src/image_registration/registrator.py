from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TypeVar, cast

import cv2
from image_keypoint import DetectionResult, KeypointDetector
from projective import (
    PerspectiveMatrix,
    register_perspective_matrix,
)

from .data import RegistratorPreprocessedData
from .parameter import ImageRegistrationParameters
from .types import UInt8Image, UInt8Mask

DetailResultT = TypeVar("DetailResultT")


@dataclass(kw_only=True)
class Registrator[DetailResultT](ABC):
    """
    Abstract base dataclass for image registration.
    """

    source_image: UInt8Image
    source_mask: UInt8Mask | None = None
    keypoint_detector: KeypointDetector | None = field(default=None, init=False)
    source_data: RegistratorPreprocessedData = field(init=False, repr=False)
    motion_matrix: PerspectiveMatrix = field(init=False, repr=False)
    previous_motion_matrix: PerspectiveMatrix = field(init=False, repr=False)

    @property
    @abstractmethod
    def params(self) -> ImageRegistrationParameters:
        """Return common registration parameters for this registrator."""

    def __post_init__(self) -> None:
        self.previous_motion_matrix = register_perspective_matrix(
            matrix=None,
            transform_type=self.params.transform_type,
        )
        self.motion_matrix = register_perspective_matrix(
            matrix=None,
            transform_type=self.params.transform_type,
        )
        self.source_data = self.preprocess(
            self.source_image,
            mask=self.source_mask,
        )

    def preprocess(
        self,
        image: UInt8Image,
        mask: UInt8Mask | None = None,
    ) -> RegistratorPreprocessedData:
        """
        Convert an input image to grayscale and detect keypoints.

        Image rescaling is delegated to ``image_keypoint`` via the ``scale_factor`` of
        its parameters.

        Parameters
        ----------
        image : UInt8Image
            Input image in grayscale or BGR format.
        mask : UInt8Mask | None
            Optional mask aligned with ``image``.

        Returns
        -------
        RegistratorPreprocessedData
            Grayscale image, detected keypoints, and optional mask.
        """
        grayscale_image: UInt8Image = cast(
            UInt8Image,
            (
                image
                if len(image.shape) == 2
                else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            ),
        )

        detection_result: DetectionResult | None = (
            None
            if self.keypoint_detector is None
            else self.keypoint_detector.detect(grayscale_image, mask=mask)
        )
        return RegistratorPreprocessedData(
            image=grayscale_image,
            detection_result=detection_result,
            mask=mask,
        )

    def run_registration_pipeline(
        self,
        target_image: UInt8Image,
        target_mask: UInt8Mask | None = None,
        initial_motion_matrix: PerspectiveMatrix | None = None,
    ) -> tuple[PerspectiveMatrix, DetailResultT]:
        """
        Run the full registration pipeline and return the motion matrix.

        Parameters
        ----------
        target_image : UInt8Image
            Target image to register against the source.
        target_mask : UInt8Mask | None
            Optional mask for the target image. The optical flow methods follow
            keypoints of the source image, which only the source mask restricts.
        initial_motion_matrix : PerspectiveMatrix | None
            Optional initial motion matrix in original image coordinates.

        Returns
        -------
        tuple[PerspectiveMatrix, DetailResultT]
            Motion matrix in original image coordinates and method-specific
            registration details.
        """
        target_data = self.preprocess(
            image=target_image,
            mask=target_mask,
        )
        combined_mask = self.create_combined_mask(
            target_mask=target_data.mask,
            source_mask=self.source_data.mask,
        )
        return self.compute_motion_matrix(
            target_data=target_data,
            combined_mask=combined_mask,
            initial_motion_matrix=initial_motion_matrix,
        )

    def create_combined_mask(
        self,
        target_mask: UInt8Mask | None,
        source_mask: UInt8Mask | None,
    ) -> UInt8Mask | None:
        """
        Create a combined mask from the target mask and the source mask.

        The combined mask selects pixels of the target image. The source mask is read at
        the same pixel positions, without moving it by the motion between the images.

        Parameters
        ----------
        target_mask : UInt8Mask | None
            Mask for the target image, or ``None`` to allow every pixel of it.
        source_mask : UInt8Mask | None
            Mask for the source image, or ``None`` to allow every pixel of it.

        Returns
        -------
        UInt8Mask | None
            Pixels that both masks allow, or ``None`` when neither mask is given.
        """
        if target_mask is None:
            return source_mask
        if source_mask is None:
            return target_mask
        return target_mask & source_mask

    @abstractmethod
    def compute_motion_matrix(
        self,
        target_data: RegistratorPreprocessedData,
        combined_mask: UInt8Mask | None = None,
        initial_motion_matrix: PerspectiveMatrix | None = None,
    ) -> tuple[PerspectiveMatrix, DetailResultT]:
        """
        Compute the motion matrix from the target data and the combined mask.

        Parameters
        ----------
        target_data : RegistratorPreprocessedData
            Preprocessed target image data.
        combined_mask : UInt8Mask | None
            Optional mask of the pixels of ``target_data.image`` to use, as
            ``create_combined_mask`` returns it.
        initial_motion_matrix : PerspectiveMatrix | None
            Optional initial motion matrix in original image coordinates.

        Returns
        -------
        tuple[PerspectiveMatrix, DetailResultT]
            Motion matrix in original image coordinates and method-specific
            registration details.
        """
