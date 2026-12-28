"""
The part of a camera image a robot's own body covers, told from where its joints put it.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import cv2
import numpy as np
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import TYPE_CHECKING

from robokudo.types.camera import CameraObservation

if TYPE_CHECKING:
    import numpy.typing as npt
    from semantic_digital_twin.robots.robot_parts import AbstractRobot

# %% silhouette


@dataclass(kw_only=True, eq=False)
class RobotSilhouette:
    """
    Projects the collision shapes of a robot into the images of a camera.

    .. note::
       Lens distortion is ignored, and the robot is taken where its joints are now, not
       where they were when the image was taken.
    """

    robot: AbstractRobot
    """
    The robot to project.
    """

    nearest_distance: float = 0.1
    """
    From which distance along the optical axis on surfaces are projected, in metres,
    which leaves out the housing of a camera the robot carries.
    """

    _body_T_corners: dict[Body, npt.NDArray[np.float64]] = field(init=False, repr=False)
    """
    The three corners of every triangle of each body, in the body's frame.
    """

    def __post_init__(self) -> None:
        """
        Read the robot's collision shapes.
        """
        self._body_T_corners = {
            body: np.asarray(body.collision.combined_mesh.triangles)
            for body in self.robot.bodies_with_collision
        }

    def covered_pixels(
        self, *, camera_observation: CameraObservation
    ) -> npt.NDArray[np.bool_]:
        """
        :param camera_observation: The camera and where it was, with a pose.
        :return: Which color image pixels lie on the robot, by row and column.
        :raises CameraPoseMissing: If the observation has no sampled pose.
        """
        resolution = camera_observation.resolution
        covered = np.zeros((resolution.height, resolution.width), dtype=np.uint8)
        for triangle in self._projected_triangles(
            camera_observation=camera_observation
        ):
            cv2.fillConvexPoly(covered, triangle, 1)
        return covered.astype(bool)

    def _projected_triangles(
        self, *, camera_observation: CameraObservation
    ) -> npt.NDArray[np.int32]:
        """
        :param camera_observation: The camera and where it was, with a pose.
        :return: The (x, y) pixels of the three corners of every triangle in front of the
            camera that may be inside the image.
        """
        world_T_camera = camera_observation.world_T_camera_or_raise()
        camera_T_world = np.linalg.inv(world_T_camera.to_np())
        corners = np.concatenate(
            [
                self._transform(
                    target_T_source=camera_T_world
                    @ body._world.compute_forward_kinematics_np(
                        root=world_T_camera.reference_frame, tip=body
                    ),
                    points=body_T_corners,
                )
                for body, body_T_corners in self._body_T_corners.items()
            ]
        )
        corners = corners[(corners[..., 2] >= self.nearest_distance).all(axis=1)]
        camera_model = camera_observation.effective_camera_model
        principal_point = camera_model.principal_point
        pixels = corners[..., :2] / corners[..., 2:] * (
            camera_model.focal_length_x,
            camera_model.focal_length_y,
        ) + (float(principal_point.x), float(principal_point.y))
        resolution = camera_observation.resolution
        is_inside = (
            (pixels.max(axis=1) >= 0)
            & (pixels.min(axis=1) < (resolution.width, resolution.height))
        ).all(axis=1)
        return np.rint(pixels[is_inside]).astype(np.int32)

    @staticmethod
    def _transform(
        *, target_T_source: npt.NDArray[np.float64], points: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param target_T_source: A homogeneous transform.
        :param points: Points in the source frame, their coordinates along the last axis.
        :return: The points in the target frame.
        """
        return points @ target_T_source[:3, :3].T + target_T_source[:3, 3]
