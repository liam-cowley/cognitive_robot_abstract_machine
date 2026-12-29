"""
Ways to tell what stands between the camera and a surface.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import cv2
import numpy as np
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.obstruction.robot_silhouette import RobotSilhouette
from robokudo.cas import CAS
from robokudo.exceptions import RobotMissing

if TYPE_CHECKING:
    import numpy.typing as npt

# %% finders


@dataclass(kw_only=True, eq=False)
class ObstructionFinder(ABC):
    """
    Tells which pixels show something that stands between the camera and a surface.
    """

    @abstractmethod
    def obstructed_pixels(self, *, cas: CAS, world: World) -> npt.NDArray[np.bool_]:
        """
        :param cas: The CAS holding the images and the camera's pose.
        :param world: The world the camera is posed in.
        :return: Which color image pixels show an obstruction, by row and column.
        """


@dataclass(kw_only=True, eq=False)
class RobotFinder(ObstructionFinder):
    """
    Finds the robot's own body where its joints put it.
    """

    margin: int = 12
    """
    How far around the robot pixels are taken to show it too, in color image pixels, for
    a camera whose pose is a little wrong.
    """

    nearest_distance: float = 0.1
    """
    From which distance along the optical axis on the robot is searched, in metres.
    """

    _silhouette: RobotSilhouette | None = field(init=False, default=None, repr=False)
    """
    Projects the robot of the world last searched.
    """

    def obstructed_pixels(self, *, cas: CAS, world: World) -> npt.NDArray[np.bool_]:
        silhouette = self._silhouette_in(world=world).covered_pixels(
            camera_observation=cas.require_camera_observation()
        )
        width = 2 * self.margin + 1
        return cv2.dilate(
            silhouette.astype(np.uint8),
            np.ones((width, width), dtype=np.uint8),
        ).astype(bool)

    def _silhouette_in(self, *, world: World) -> RobotSilhouette:
        """
        :param world: A world holding the robot.
        :return: What projects the robot into an image.
        :raises RobotMissing: If the world holds not exactly one robot.
        """
        robots = world.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        )
        if len(robots) != 1:
            raise RobotMissing(
                context="finding the robot's body", robot_count=len(robots)
            )
        if (
            self._silhouette is None
            or self._silhouette.robot is not robots[0]
            or self._silhouette.nearest_distance != self.nearest_distance
        ):
            self._silhouette = RobotSilhouette(
                robot=robots[0], nearest_distance=self.nearest_distance
            )
        return self._silhouette
