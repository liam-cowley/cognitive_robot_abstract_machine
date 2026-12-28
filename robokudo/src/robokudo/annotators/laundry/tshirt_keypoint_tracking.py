"""
Keeps the keypoints of a T-shirt where they were while something hides or confuses them.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from krrood_spatial_math.spatial_types import Point3Dimensional
from py_trees.common import Status

from robokudo.annotators.core import BaseAnnotator
from robokudo.annotators.laundry.keypoint_tracker import KeypointTracker
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types.camera import CameraObservation, RegisteredDepthImage
from robokudo.types.cv import Point2D
from robokudo.types.scene import ObjectHypothesis
from robokudo.types.tshirt_keypoints import (
    DetectedTShirtKeypoint,
    GarmentKeypoint,
    TShirtKeypointAnnotation,
    TShirtKeypointPosition,
)

# %% configuration


@dataclass(kw_only=True)
class TShirtKeypointTrackingParameters(AnnotatorParameters):
    """
    Parameters of the TShirtKeypointTrackingAnnotator.
    """

    tracker: KeypointTracker = field(default_factory=KeypointTracker)
    """
    Decides which of the keypoints found in a frame to believe.
    """

    occluder_distance: float = 0.05
    """
    How much nearer to the camera than a keypoint something has to be to count as hiding
    it, in metres.
    """


@dataclass(kw_only=True)
class TShirtKeypointTrackingDescriptor(
    AnnotatorDescriptor[TShirtKeypointTrackingParameters]
):
    """
    Declarative configuration of :class:`TShirtKeypointTrackingAnnotator`.
    """

    parameters: TShirtKeypointTrackingParameters = field(
        default_factory=TShirtKeypointTrackingParameters.from_defaults
    )
    """
    Effective settings initialized from application and annotator defaults.
    """


# %% annotator


@dataclass(kw_only=True, eq=False)
class TShirtKeypointTrackingAnnotator(BaseAnnotator[TShirtKeypointTrackingDescriptor]):
    """
    Replaces the keypoints found on a T-shirt by where the frames so far tell they lie,
    those not found in this frame included.

    .. note::
       It follows one T-shirt: of several in a frame, the one with the most keypoints.
    """

    _confidences: dict[GarmentKeypoint, float] = field(
        init=False, default_factory=dict, repr=False
    )
    """
    How sure the detector was of each keypoint when it last found it.
    """

    def update(self) -> Status:
        """
        Replace the keypoints of the T-shirt in the CAS, if it holds one.
        """
        cas = self.get_cas()
        annotations = [
            annotation
            for hypothesis in cas.filter_annotations_by_type(
                type_to_include=ObjectHypothesis
            )
            for annotation in hypothesis.annotations
            if isinstance(annotation, TShirtKeypointAnnotation)
        ]
        if len(annotations) == 0:
            return Status.SUCCESS
        annotation = max(annotations, key=lambda found: len(found.keypoints))
        observation = cas.require_camera_observation()
        visible = self.visible_keypoints(
            keypoints=annotation.keypoints, depth=RegisteredDepthImage.from_cas(cas=cas)
        )
        self._confidences |= {
            found.position.keypoint: found.position.confidence for found in visible
        }
        self.descriptor.parameters.tracker.update(
            positions={
                found.position.keypoint: found.position.point.to_np()[:3]
                for found in visible
            },
            time=observation.timestamp_nanoseconds * 1e-9,
        )
        annotation.keypoints = self.tracked_keypoints(camera_observation=observation)
        return Status.SUCCESS

    def visible_keypoints(
        self, *, keypoints: list[DetectedTShirtKeypoint], depth: RegisteredDepthImage
    ) -> list[DetectedTShirtKeypoint]:
        """
        :param keypoints: The keypoints found in a frame.
        :param depth: The depth image of the same frame.
        :return: Those with nothing in front of them, as far as the camera measured the
            distance there.
        """
        if len(keypoints) == 0:
            return []
        measured = depth.camera_points(
            color_pixels=np.array(
                [[found.pixel.x, found.pixel.y] for found in keypoints]
            )
        )[:, 2]
        expected = self._points_in_camera(
            points=np.array([found.position.point.to_np()[:3] for found in keypoints]),
            world_T_camera=depth.world_T_camera.to_np(),
        )[:, 2]
        return [
            found
            for found, is_visible in zip(
                keypoints,
                measured > expected - self.descriptor.parameters.occluder_distance,
            )
            if is_visible
        ]

    def tracked_keypoints(
        self, *, camera_observation: CameraObservation
    ) -> list[DetectedTShirtKeypoint]:
        """
        :param camera_observation: The camera and where it was, with a pose.
        :return: Every keypoint seen so far, in the order of :class:`GarmentKeypoint`, at
            its kept position and the pixel the camera sees that at.
        """
        tracks = self.descriptor.parameters.tracker.tracks
        world_T_camera = camera_observation.world_T_camera_or_raise()
        intrinsic_matrix = camera_observation.effective_camera_model.intrinsic_matrix
        tracked = []
        for keypoint in GarmentKeypoint:
            if keypoint not in tracks:
                continue
            position = tracks[keypoint].position
            [ray] = self._points_in_camera(
                points=position[np.newaxis], world_T_camera=world_T_camera.to_np()
            )
            column, row, scale = intrinsic_matrix @ ray
            tracked.append(
                DetectedTShirtKeypoint(
                    pixel=Point2D(x=round(column / scale), y=round(row / scale)),
                    position=TShirtKeypointPosition(
                        keypoint=keypoint,
                        point=Point3Dimensional(
                            *position, reference_frame=world_T_camera.reference_frame
                        ),
                        confidence=self._confidences[keypoint],
                    ),
                )
            )
        return tracked

    @staticmethod
    def _points_in_camera(
        *, points: npt.NDArray[np.float64], world_T_camera: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param points: Points in the world, one (x, y, z) per row.
        :param world_T_camera: The pose of the camera's optical frame in the world.
        :return: The points in the optical frame.
        """
        return (points - world_T_camera[:3, 3]) @ world_T_camera[:3, :3]
