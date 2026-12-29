"""
How far a cloth lies from where it was last seen as a whole.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood_spatial_math.spatial_types import Vector3Dimensional

from robokudo.types.core import Annotation

# %% the shift


@dataclass(kw_only=True)
class ClothShiftAnnotation(Annotation):
    """
    The way from where a cloth's outline was expected to where the camera sees it.

    Added to a grasp point chosen on the expected cloth, it leads to the same point of
    the cloth seen.
    """

    shift: Vector3Dimensional
    """
    The way along the surface the cloth lies on, in metres.
    """

    mean_distance: float
    """
    How far the shifted outline still lies from the one seen on average, in metres
    across the line of sight.
    """
