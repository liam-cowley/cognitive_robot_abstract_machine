"""
Where to get what an obstruction hides from.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass

from semantic_digital_twin.world import World
from typing_extensions import TYPE_CHECKING

from robokudo.cas import CAS
from robokudo.types.annotation import Plane

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

# %% what is behind an obstruction


@dataclass(kw_only=True, eq=False)
class BackgroundPicture:
    """
    What the camera would see without an obstruction.
    """

    color: npt.NDArray[np.uint8]
    """
    The color of each color image pixel, in BGR channel order.
    """

    depth: npt.NDArray[np.float32]
    """
    How far away each color image pixel lies along the optical axis, in metres.
    """

    is_known: npt.NDArray[np.bool_]
    """
    Which color image pixels the source can show.
    """


@dataclass(kw_only=True, eq=False)
class BackgroundSource(ABC):
    """
    Shows what an obstruction hides.
    """

    @abstractmethod
    def background(
        self,
        *,
        cas: CAS,
        plane: Plane,
        is_obstructed: npt.NDArray[np.bool_],
        world: World,
    ) -> BackgroundPicture:
        """
        :param cas: The CAS holding the images and the camera's pose.
        :param plane: The surface behind the obstruction, in the camera's optical frame.
        :param is_obstructed: Which color image pixels show the obstruction.
        :param world: The world the camera is posed in.
        :return: What the camera would see without the obstruction.
        """
