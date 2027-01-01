from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from image_keypoint import KeypointDetector, KeypointMatcher, MatchedDetections
from projective import PerspectiveMatrix

from ...data import RegistratorPreprocessedData
from ...parameter import ImageRegistrationParameters
from ...registrator import Registrator
from ...types import UInt8Mask
from .parameter import KPMatchingRegistrationParameters


@dataclass(kw_only=True)
class KPMatchingRegistrator(Registrator[MatchedDetections]):
    """
    Keypoint-matching image registration processor.
    """

    registration_params: KPMatchingRegistrationParameters
    processor: KeypointMatcher = field(init=False, repr=False)

    @property
    @override
    def params(self) -> ImageRegistrationParameters:
        return self.registration_params

    def __post_init__(self) -> None:
        self.keypoint_detector: KeypointDetector | None = (
            self.registration_params.kp_detection_parameters.build_detector()
        )
        self.processor = KeypointMatcher(
            parameters=self.registration_params.kp_matching_parameters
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
        return target_mask & source_mask

    @override
    def compute_motion_matrix(
        self,
        target_data: RegistratorPreprocessedData,
        combined_mask: UInt8Mask | None = None,
        initial_motion_matrix: PerspectiveMatrix | None = None,
    ) -> tuple[PerspectiveMatrix, MatchedDetections]:
        """
        Compute the motion matrix from matched keypoint correspondences.

        Parameters
        ----------
        target_data : RegistratorPreprocessedData
            Preprocessed target image data.
        combined_mask : UInt8Mask | None
            Unused for keypoint matching; kept for interface compatibility.
        initial_motion_matrix : PerspectiveMatrix | None
            Unused for keypoint matching; kept for interface compatibility.

        Returns
        -------
        tuple[PerspectiveMatrix, MatchedDetections]
            Motion matrix in original image coordinates and the matched
            keypoints.
        """
        del combined_mask, initial_motion_matrix

        source_detection_result = self.source_data.detection_result
        target_detection_result = target_data.detection_result
        if source_detection_result is None or target_detection_result is None:
            raise ValueError("Keypoint detection results are not available.")

        matched_detections = self.processor.match(
            query=source_detection_result,
            gallery=target_detection_result,
        )
        transform_type = self.params.transform_type
        motion_matrix, _ = transform_type.perspective_class.create_from_points(
            origin_points=matched_detections.query_coordinates,
            destination_points=matched_detections.gallery_coordinates,
            ransac_th=self.params.ransac_th,
        )
        return motion_matrix, matched_detections
