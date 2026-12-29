"""
A synthetic frame of a camera in a hand that sees one end of a cloth lying on a table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from robokudo.annotators.laundry.cloth_segmenter import ClothSegmenter
from robokudo.cas import CAS, CASViews
from robokudo.types.cloth_edges import ClothEdgeAnnotation
from robokudo.types.cv import ColorToDepthRatio, Rect
from typing_extensions import TYPE_CHECKING

from .table_from_above import TableFromAboveScene

if TYPE_CHECKING:
    from robokudo.types.camera import CameraObservation

# %% the scene


@dataclass(kw_only=True)
class ClothBelowHandScene(TableFromAboveScene):
    """
    A camera in a hand sees the end of a rectangular cloth that reaches out of the image
    to the left, and measures no depth.
    """

    image_size: int = 300
    """
    Width and height of the color image, in pixels.
    """

    table_depth: int = 200
    """
    Distance from the camera to the table, in millimetres.
    """

    cloth_corners: tuple[tuple[float, float], tuple[float, float]] = (
        (-0.5, -0.1),
        (0.06, 0.12),
    )
    """
    The least and the greatest (x, y) of the cloth in the world, in metres.
    """

    camera_position: tuple[float, float] = (0.0, 0.0)
    """
    The (x, y) of the camera in the world, in metres.
    """

    camera_tilt: float = 0.0
    """
    How far the camera is tilted from looking straight down, in radians.
    """

    camera_turn: float = 0.0
    """
    How far the camera is turned around the world's z-axis, in radians.
    """

    finger_region: Rect | None = None
    """
    The pixels a finger of the hand covers, or ``None`` if none is in view.
    """

    finger_gray_level: int = 40
    """
    Brightness of the finger.
    """

    cloth_gray_level: int = 200
    """
    Brightness of the cloth.
    """

    @property
    def pixel_size(self) -> float:
        """
        How much of the table a pixel shows if the camera looks straight down, in
        metres.
        """
        return self.table_depth / 1000 / self.camera_model.focal_length_x

    def camera_observation(self) -> CameraObservation:
        observation = super().camera_observation()
        x, y = self.camera_position
        return observation.copy_with_world_T_camera(
            world_T_camera=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x,
                y=y,
                z=self.table_depth / 1000,
                roll=math.pi + self.camera_tilt,
                yaw=self.camera_turn,
                reference_frame=self.world_frame,
                child_frame=observation.camera.root,
            )
        )

    def points_on_table(self) -> npt.NDArray[np.float64]:
        """
        :return: The (x, y) in the world of what the middle of each pixel shows, by row
            and column.
        """
        middles = np.arange(self.image_size) + 0.5
        columns, rows = np.meshgrid(middles, middles)
        model = self.camera_model
        rays = np.stack(
            [
                (columns - float(model.principal_point.x)) / model.focal_length_x,
                (rows - float(model.principal_point.y)) / model.focal_length_y,
                np.ones_like(columns),
            ],
            axis=-1,
        )
        world_T_camera = self.camera_observation().world_T_camera.to_np()
        rays = rays @ world_T_camera[:3, :3].T
        reach = -world_T_camera[2, 3] / rays[..., 2:]
        return world_T_camera[:2, 3] + reach * rays[..., :2]

    def color_image(self) -> npt.NDArray[np.uint8]:
        image = self.table_image()
        least, greatest = self.cloth_corners
        points = self.points_on_table()
        is_cloth = ((points >= least) & (points < greatest)).all(axis=-1)
        image[is_cloth] = self.cloth_gray_level
        if self.finger_region is not None:
            image[self.finger_pixels()] = self.finger_gray_level
        return image

    def depth_image(self) -> npt.NDArray[np.uint16]:
        return self.table_depth_image()

    def cas(self) -> CAS:
        cas = CAS()
        cas.set(view_name=CASViews.COLOR_IMAGE, value=self.color_image())
        cas.set(view_name=CASViews.COLOR_TO_DEPTH_RATIO, value=ColorToDepthRatio())
        cas.camera_observation = self.camera_observation()
        return cas

    def finger_pixels(self) -> npt.NDArray[np.bool_]:
        """
        :return: Which pixels show the finger.
        """
        is_finger = np.zeros((self.image_size, self.image_size), dtype=bool)
        if self.finger_region is not None:
            left, top, right, bottom = self.finger_region.get_corner_points()
            is_finger[top:bottom, left:right] = True
        return is_finger

    def cloth_seen_elsewhere(
        self, *, off_by: tuple[float, float], point_spacing: float = 0.003
    ) -> ClothEdgeAnnotation:
        """
        :param off_by: How far the cloth was seen from where it lies, along the world's
            x-axis and y-axis, in metres.
        :param point_spacing: The distance between points of the outline, in metres.
        :return: What a camera that saw the whole cloth there made of it.
        """
        (left, near), (right, far) = self.cloth_corners
        corners = np.array([(left, near), (right, near), (right, far), (left, far)])
        points = np.concatenate(
            [
                np.linspace(
                    start,
                    end,
                    round(np.linalg.norm(end - start) / point_spacing),
                    endpoint=False,
                )
                for start, end in zip(corners, np.roll(corners, -1, axis=0))
            ]
        )
        return ClothEdgeAnnotation(
            outline=np.column_stack([points + off_by, np.zeros(len(points))])
        )


# %% telling the cloth apart


@dataclass(kw_only=True, eq=False)
class BrightnessSegmenter(ClothSegmenter):
    """
    Takes everything as bright as the first example for the cloth.
    """

    examples_on_cloth: list[npt.NDArray[np.float64]] = field(default_factory=list)
    """
    The examples of the cloth it was given, one array per image.
    """

    examples_beside_cloth: list[npt.NDArray[np.float64]] = field(default_factory=list)
    """
    The examples of what is not cloth it was given, one array per image.
    """

    def cloth_pixels(
        self,
        *,
        color_image: npt.NDArray[np.uint8],
        on_cloth: npt.NDArray[np.float64],
        beside_cloth: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.bool_]:
        self.examples_on_cloth.append(on_cloth)
        self.examples_beside_cloth.append(beside_cloth)
        column, row = on_cloth[0].astype(int)
        return (color_image == color_image[row, column]).all(axis=2)
