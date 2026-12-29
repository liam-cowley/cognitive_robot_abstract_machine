"""
What stands between the camera and the surface perception looks at.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.types.core import Annotation

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


@dataclass(kw_only=True)
class ObstructionAnnotation(Annotation):
    """
    The part of the color image that shows something in front of the surface looked at,
    such as the robot's arm.
    """

    is_obstructed: npt.NDArray[np.bool_]
    """
    Which color image pixels show an obstruction, by row and column.
    """
