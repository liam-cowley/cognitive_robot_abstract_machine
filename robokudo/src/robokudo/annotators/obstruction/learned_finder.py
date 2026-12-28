"""
Finds the robot and people in front of a surface with a neural network.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
from semantic_digital_twin.world import World
from torch.export.passes import move_to_device_pass
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.obstruction.obstruction_finder import (
    ObstructionFinder,
    RobotFinder,
)
from robokudo.cas import CAS

if TYPE_CHECKING:
    import numpy.typing as npt

# %% finder


@dataclass(kw_only=True, eq=False)
class LearnedFinder(ObstructionFinder):
    """
    Finds the robot's body and people's arms and hands, but not the garment they hold.

    The network gets the color image and where the robot's joints put it, and tells for
    each pixel how likely it shows the robot and how likely a person.
    """

    model_file: Path
    """
    The network, as :func:`torch.export.save` writes it.
    """

    robot_finder: RobotFinder | None = field(
        default_factory=lambda: RobotFinder(margin=0)
    )
    """
    Tells the network where the joints put the robot, or ``None`` to have it find the
    robot in the color image alone.
    """

    minimum_likelihood: float = 0.5
    """
    From which likelihood on a pixel shows an obstruction.
    """

    certain_depth: int = 10
    """
    From how deep inside the robot's outline on pixels are taken to show the robot
    whatever the network tells, in color image pixels.
    """

    margin: int = 3
    """
    How far around an obstruction pixels are taken to show it too, in color image
    pixels.
    """

    input_resolution: CameraResolution = field(
        default_factory=lambda: CameraResolution(width=320, height=240)
    )
    """
    The size of the images the network was trained on.
    """

    device: torch.device = field(
        default_factory=lambda: torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    )
    """
    What the network runs on.
    """

    _network: torch.nn.Module = field(init=False, repr=False)
    """
    The network read from :attr:`model_file`.
    """

    def __post_init__(self) -> None:
        """
        Read the network.
        """
        self._network = move_to_device_pass(
            torch.export.load(self.model_file), self.device
        ).module()

    def obstructed_pixels(self, *, cas: CAS, world: World) -> npt.NDArray[np.bool_]:
        height, width = cas.color_image.shape[:2]
        robot = self._robot_pixels(cas=cas, world=world)
        likelihood = cv2.resize(
            self._likelihoods(color_image=cas.color_image, robot=robot).max(axis=0),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        # the image goes on beyond its border as the robot does
        surely_robot = cv2.erode(
            robot, self._square(reach=self.certain_depth), borderValue=255
        )
        is_obstructed = (likelihood > self.minimum_likelihood) | (surely_robot > 0)
        return cv2.dilate(
            is_obstructed.astype(np.uint8), self._square(reach=self.margin)
        ).astype(bool)

    @staticmethod
    def _square(*, reach: int) -> npt.NDArray[np.uint8]:
        """
        :param reach: How many pixels to each side the neighbourhood reaches.
        :return: The neighbourhood of a pixel that morphological operations look at.
        """
        return np.ones((2 * reach + 1, 2 * reach + 1), dtype=np.uint8)

    def _robot_pixels(self, *, cas: CAS, world: World) -> npt.NDArray[np.uint8]:
        """
        :param cas: The CAS holding the images and the camera's pose.
        :param world: The world holding the robot.
        :return: An image that is white where the joints put the robot.
        """
        if self.robot_finder is None:
            return np.zeros(cas.color_image.shape[:2], dtype=np.uint8)
        is_robot = self.robot_finder.obstructed_pixels(cas=cas, world=world)
        return is_robot.astype(np.uint8) * np.iinfo(np.uint8).max

    def _likelihoods(
        self,
        *,
        color_image: npt.NDArray[np.uint8],
        robot: npt.NDArray[np.uint8],
    ) -> npt.NDArray[np.float32]:
        """
        :param color_image: The color image in BGR channel order.
        :param robot: An image that is white where the joints put the robot.
        :return: How likely each pixel at :attr:`input_resolution` shows the robot and a
            person, one image after the other.
        """
        size = (self.input_resolution.width, self.input_resolution.height)
        network_input = cv2.resize(
            np.dstack([color_image[..., ::-1], robot]),
            size,
            interpolation=cv2.INTER_AREA,
        )
        with torch.inference_mode():
            likelihoods = self._network(
                torch.from_numpy(network_input)
                .to(self.device)
                .permute(2, 0, 1)[None]
                .contiguous()
            )
        return likelihoods[0].float().cpu().numpy()
