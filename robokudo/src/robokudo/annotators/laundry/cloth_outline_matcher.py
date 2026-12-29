"""
Finds how far a cloth has moved from the part of its outline a camera sees.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import cv2
import numpy as np
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy.typing as npt

    from robokudo.types.camera import CameraObservation

# %% points in the image


@dataclass(kw_only=True)
class ProjectedPoints:
    """
    Where points of the world are seen in an image.
    """

    pixels: npt.NDArray[np.float64]
    """
    The (x, y) of the pixel each point is seen at, one per row.
    """

    distances: npt.NDArray[np.float64]
    """
    How far along the optical axis each point lies, in metres.
    """

    is_in_image: npt.NDArray[np.bool_]
    """
    Which of the points lie in front of the camera and inside the image.
    """

    pixels_from_middle: npt.NDArray[np.float64]
    """
    How far from the camera's principal point each point is seen, in pixels.
    """

    @classmethod
    def from_world_points(
        cls,
        *,
        points: npt.NDArray[np.float64],
        camera_observation: CameraObservation,
        border: int,
    ) -> ProjectedPoints:
        """
        :param points: The (x, y, z) of points in the world, along the last axis.
        :param camera_observation: The camera and where it was, with a pose.
        :param border: How many pixels at the image's border count as outside.
        :return: Where the camera sees the points, ignoring what may hide them.
        """
        camera_T_world = camera_observation.camera_T_world.to_np()
        camera_P_points = points @ camera_T_world[:3, :3].T + camera_T_world[:3, 3]
        distances = camera_P_points[..., 2]
        model = camera_observation.effective_camera_model
        with np.errstate(divide="ignore", invalid="ignore"):
            from_middle = (
                camera_P_points[..., :2]
                / distances[..., np.newaxis]
                * (model.focal_length_x, model.focal_length_y)
            )
        pixels = from_middle + (
            float(model.principal_point.x),
            float(model.principal_point.y),
        )
        resolution = camera_observation.resolution
        is_in_image = (
            (distances > 0.0)
            & (pixels >= border).all(axis=-1)
            & (pixels < (resolution.width - border, resolution.height - border)).all(
                axis=-1
            )
        )
        return cls(
            pixels=pixels,
            distances=distances,
            is_in_image=is_in_image,
            pixels_from_middle=np.linalg.norm(from_middle, axis=-1),
        )


# %% the match


@dataclass(kw_only=True)
class OutlineMatch:
    """
    How an outline has to be shifted to lie on the one seen.
    """

    shift: npt.NDArray[np.float64]
    """
    The (x, y) by which to shift the outline in the world, in metres.
    """

    mean_distance: float
    """
    How far the points of the shifted outline in view lie from the one seen on average,
    in metres across the line of sight.
    """


@dataclass(kw_only=True)
class ClothOutlineMatcher:
    """
    Shifts the known outline of a cloth along the horizontal surface it lies on until it
    fits what the camera sees of it.
    """

    farthest_shift: float = 0.04
    """
    How far from the starting shift to search, in metres.
    """

    search_step_sizes: tuple[float, ...] = (0.005, 0.002, 0.0007)
    """
    The distances between neighbouring shifts compared, from coarse to fine, in metres.
    """

    refining_steps: int = 3
    """
    How many steps to each side are compared once the first step size gave a shift.
    """

    largest_counted_distance: float = 0.012
    """
    The distance any point of the outline that lies farther from the one seen counts
    with, in metres across the line of sight.
    """

    least_gain: float = 0.02
    """
    How much closer the outlines have to come on average for each metre a shift leads
    farther from the start, in metres.
    """

    fewest_points: int = 25
    """
    How many points of the outline, and how many pixels of the cloth's edge, have to be
    in view for a match.
    """

    ignored_border_in_pixels: int = 4
    """
    How many pixels at the image's border and around what hides the cloth are ignored.
    """

    def match(
        self,
        *,
        outline: npt.NDArray[np.float64],
        is_cloth: npt.NDArray[np.bool_],
        is_hidden: npt.NDArray[np.bool_],
        camera_observation: CameraObservation,
        start: npt.NDArray[np.float64],
    ) -> OutlineMatch | None:
        """
        :param outline: The (x, y, z) of the points of the known outline in the world.
        :param is_cloth: Which pixels show the cloth, by row and column.
        :param is_hidden: Which pixels show something that may hide the cloth.
        :param camera_observation: The camera and where it was, with a pose.
        :param start: The (x, y) of the shift to search around, in metres.
        :return: The shift that fits best, not leading any way that the view leaves open,
            or ``None`` if too little of the outline is in view or the cloth may lie
            farther away than searched.
        """
        width = 2 * self.ignored_border_in_pixels + 1
        is_hidden = cv2.dilate(
            is_hidden.astype(np.uint8), np.ones((width, width), dtype=np.uint8)
        ).astype(bool)
        is_edge = self._visible_cloth_edge(is_cloth=is_cloth, is_hidden=is_hidden)
        if np.count_nonzero(is_edge) < self.fewest_points:
            return None
        pixels_to_edge = cv2.distanceTransform(
            (~is_edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5
        )
        shifts = start + self._shifts_around_zero(
            step_size=self.search_step_sizes[0], reach=self.farthest_shift
        )
        for step_size, next_step_size in zip(
            self.search_step_sizes, (*self.search_step_sizes[1:], None)
        ):
            distances = self._mean_distances(
                shifts=shifts,
                start=start,
                outline=outline,
                pixels_to_edge=pixels_to_edge,
                is_hidden=is_hidden,
                camera_observation=camera_observation,
            )
            if np.isinf(distances).all():
                return None
            from_start = np.linalg.norm(shifts - start, axis=1)
            best = int((distances + self.least_gain * from_start).argmin())
            if from_start[best] > self.farthest_shift - step_size / 2:
                return None
            if next_step_size is not None:
                shifts = shifts[best] + self._shifts_around_zero(
                    step_size=next_step_size, reach=self.refining_steps * next_step_size
                )
        [mean_distance] = self._mean_distances(
            shifts=shifts[[best]],
            start=shifts[best],
            outline=outline,
            pixels_to_edge=pixels_to_edge,
            is_hidden=is_hidden,
            camera_observation=camera_observation,
        )
        return OutlineMatch(shift=shifts[best], mean_distance=float(mean_distance))

    def _visible_cloth_edge(
        self, *, is_cloth: npt.NDArray[np.bool_], is_hidden: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.bool_]:
        """
        :param is_cloth: Which pixels show the cloth.
        :param is_hidden: Which pixels show or adjoin something that may hide it.
        :return: The pixels at which the cloth ends, not merely the view of it.
        """
        contours, _ = cv2.findContours(
            is_cloth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        is_edge = np.zeros(is_cloth.shape, dtype=np.uint8)
        cv2.drawContours(
            is_edge,
            [contour for contour in contours if len(contour) >= self.fewest_points],
            -1,
            1,
        )
        is_edge = is_edge.astype(bool) & ~is_hidden
        height, width = is_edge.shape
        border = self.ignored_border_in_pixels
        is_inside = np.zeros_like(is_edge)
        is_inside[border : height - border, border : width - border] = True
        return is_edge & is_inside

    @staticmethod
    def _shifts_around_zero(
        *, step_size: float, reach: float
    ) -> npt.NDArray[np.float64]:
        """
        :param step_size: The distance between neighbouring shifts, in metres.
        :param reach: How far the longest shifts go, in metres.
        :return: The (x, y) of the shifts on a square grid within a circle, one per row.
        """
        step_count = round(reach / step_size)
        steps = np.arange(-step_count, step_count + 1, dtype=np.float64)
        shifts = np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
        return step_size * shifts[np.linalg.norm(shifts, axis=1) <= step_count]

    def _mean_distances(
        self,
        *,
        shifts: npt.NDArray[np.float64],
        start: npt.NDArray[np.float64],
        outline: npt.NDArray[np.float64],
        pixels_to_edge: npt.NDArray[np.float32],
        is_hidden: npt.NDArray[np.bool_],
        camera_observation: CameraObservation,
    ) -> npt.NDArray[np.float64]:
        """
        :param shifts: The (x, y) of the shifts to compare, one per row.
        :param start: The (x, y) of the shift the search started from.
        :param outline: The (x, y, z) of the points of the known outline.
        :param pixels_to_edge: How far each pixel is from the cloth's visible edge.
        :param is_hidden: Which pixels show or adjoin something that may hide the cloth.
        :param camera_observation: The camera and where it was, with a pose.
        :return: The mean distance of the points from the edge for each shift, in metres
            across the line of sight, infinite where too few are visible. Points in view at the
            start that the shift takes out of view count as lying far away.
        """
        compared = np.vstack([start, shifts])
        shifts_in_space = np.column_stack([compared, np.zeros(len(compared))])
        projected = ProjectedPoints.from_world_points(
            points=outline[np.newaxis] + shifts_in_space[:, np.newaxis],
            camera_observation=camera_observation,
            border=self.ignored_border_in_pixels,
        )
        columns, rows = np.where(
            projected.is_in_image[..., np.newaxis], projected.pixels, 0.0
        ).T
        is_visible = (
            projected.is_in_image & ~is_hidden[rows.astype(int), columns.astype(int)].T
        )
        # between the pixels' middles, so that shifts of less than a pixel differ
        in_pixels = cv2.remap(
            pixels_to_edge,
            (columns.T - 0.5).astype(np.float32),
            (rows.T - 0.5).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        distances = (
            in_pixels
            * projected.distances
            / camera_observation.effective_camera_model.focal_length_x
        )
        was_visible, is_visible = is_visible[0], is_visible[1:]
        counted = np.where(
            is_visible,
            np.minimum(distances[1:], self.largest_counted_distance),
            np.where(was_visible, self.largest_counted_distance, 0.0),
        )
        counts = (is_visible | was_visible).sum(axis=1)
        return np.where(
            is_visible.sum(axis=1) >= self.fewest_points,
            counted.sum(axis=1) / np.maximum(counts, 1),
            np.inf,
        )
