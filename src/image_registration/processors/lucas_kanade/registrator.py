from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from image_keypoint import KeypointDetector, SparseFlowProcessor, SparseFlowResult
from projective import PerspectiveMatrix

from ...data import RegistratorPreprocessedData
from ...parameter import ImageRegistrationParameters
from ...registrator import Registrator
from ...types import UInt8Mask
from .parameter import LucasKanadeRegistrationParameters


@dataclass(kw_only=True)
class LucasKanadeRegistrator(Registrator[SparseFlowResult]):
    """
    Pyramid Lucas-Kanade optical flow registration processor.
    """

    registration_params: LucasKanadeRegistrationParameters
    processor: SparseFlowProcessor = field(init=False, repr=False)

    @property
    @override
    def params(self) -> ImageRegistrationParameters:
        return self.registration_params

    def __post_init__(self) -> None:
        flow_parameters = self.registration_params.optical_flow_parameters
        self.keypoint_detector: KeypointDetector | None = (
            flow_parameters.detection.build_detector()
        )
        self.processor = SparseFlowProcessor(
            parameters=flow_parameters,
            detector=self.keypoint_detector,
        )
        super().__post_init__()

    @override
    def create_combined_mask(
        self,
        target_mask: UInt8Mask | None,
        source_mask: UInt8Mask | None,
    ) -> UInt8Mask | None:
        if target_mask is None or source_mask is None:
            return None
        return source_mask

    @override
    def compute_motion_matrix(
        self,
        target_data: RegistratorPreprocessedData,
        combined_mask: UInt8Mask | None = None,
        initial_motion_matrix: PerspectiveMatrix | None = None,
    ) -> tuple[PerspectiveMatrix, SparseFlowResult]:
        """
        Compute the motion matrix from Lucas-Kanade optical flow correspondences.

        Parameters
        ----------
        target_data : RegistratorPreprocessedData
            Preprocessed target image data.
        combined_mask : UInt8Mask | None
            Unused for Lucas-Kanade registration; kept for interface compatibility.
            The source mask already restricts the keypoints.
        initial_motion_matrix : PerspectiveMatrix | None
            Unused for Lucas-Kanade registration; kept for interface compatibility.

        Returns
        -------
        tuple[PerspectiveMatrix, SparseFlowResult]
            Motion matrix in original image coordinates and Lucas-Kanade flow
            details.
        """
        del combined_mask, initial_motion_matrix

        source_detection_result = self.source_data.detection_result
        if source_detection_result is None:
            raise ValueError("Keypoint detection results are not available.")
        if source_detection_result.is_empty:
            raise ValueError("No keypoints were detected on the source image.")

        flow_result = self.processor.run(
            source_image=self.source_data.image,
            target_image=target_data.image,
            source_coordinates=source_detection_result.keypoints.coordinates,
        )
        tracked = flow_result.tracked()
        transform_type = self.params.transform_type
        motion_matrix, _ = transform_type.perspective_class.create_from_points(
            origin_points=tracked.source_coordinates,
            destination_points=tracked.target_coordinates,
            ransac_th=self.params.ransac_th,
        )
        return motion_matrix, flow_result
