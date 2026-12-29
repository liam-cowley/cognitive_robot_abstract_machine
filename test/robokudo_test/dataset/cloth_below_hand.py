"""
A synthetic frame of a camera in a hand that sees one end of a cloth lying on a table.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from robokudo.annotators.laundry.cloth_segmenter import ClothSegmenter
from robokudo.types.cloth_edges import ClothEdgeAnnotation
from robokudo.types.cv import Rect

from .table_from_above import TableFromAboveScene

# %% the scene


@dataclass(kw_only=True)
class ClothBelowHandScene(TableFromAboveScene):
    """
    A camera twenty centimetres above a table sees the end of a rectangular cloth that
    reaches out of the image to the left.
    """

    image_size: int = 300
    """
    Width and height of the color and depth images, in pixels, each of which shows two
    millimetres of the table.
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

    def color_image(self) -> npt.NDArray[np.uint8]:
        image = self.table_image()
        (left, near), (right, far) = self.cloth_corners
        model = self.camera_model
        pixels_per_metre = model.focal_length_x / (self.table_depth / 1000)
        middle = self.image_size / 2
        columns, rows = (
            [round(middle + sign * value * pixels_per_metre) for value in values]
            for sign, values in ((1, (left, right)), (-1, (far, near)))
        )
        image[max(rows[0], 0) : rows[1], max(columns[0], 0) : columns[1]] = (
            self.cloth_gray_level
        )
        if self.finger_region is not None:
            image[self.finger_pixels()] = self.finger_gray_level
        return image

    def depth_image(self) -> npt.NDArray[np.uint16]:
        return self.table_depth_image()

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
        self, *, off_by: tuple[float, float]
    ) -> ClothEdgeAnnotation:
        """
        :param off_by: How far the cloth was seen from where it lies, along the world's
            x-axis and y-axis, in metres.
        :return: What a camera that saw the whole cloth there made of it.
        """
        (left, near), (right, far) = self.cloth_corners
        corners = np.array([(left, near), (right, near), (right, far), (left, far)])
        shares = np.linspace(0.0, 1.0, 100, endpoint=False)[:, np.newaxis]
        points = np.concatenate(
            [
                (1 - shares) * start + shares * end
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
