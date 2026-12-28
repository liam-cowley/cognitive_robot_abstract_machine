"""
What a camera last saw of each place on a surface, such as a table top, to show it where
something hides it now.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import cv2
import numpy as np
from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
from semantic_digital_twin.world import World
from typing_extensions import TYPE_CHECKING, Self

from robokudo.annotators.laundry.cloth_edges import ClothEdgeAnnotator
from robokudo.annotators.obstruction.background_source import (
    BackgroundPicture,
    BackgroundSource,
)
from robokudo.cas import CAS
from robokudo.types.annotation import Plane
from robokudo.types.camera import CameraObservation, RegisteredDepthImage

if TYPE_CHECKING:
    import numpy.typing as npt

# %% pictures of a surface


@dataclass(kw_only=True, eq=False)
class SurfacePicture:
    """
    The color of what lies on a surface and how high it reaches, pixel by pixel.
    """

    color: npt.NDArray[np.uint8]
    """
    The color of each pixel.
    """

    heights: npt.NDArray[np.float32]
    """
    How far above the surface each pixel lies, in metres.
    """

    is_known: npt.NDArray[np.bool_]
    """
    Which pixels show the surface or what lies on it.
    """


# %% the camera's rays above a surface


@dataclass(kw_only=True, eq=False)
class SurfaceRays:
    """
    Turns distances from a camera into heights above a surface and back, for every color
    image pixel at once.
    """

    camera_height: float
    """
    How far above the surface the camera is, in metres.
    """

    descents: npt.NDArray[np.float32]
    """
    How far each pixel's ray comes down on each metre along the optical axis, by row and
    column.
    """

    @classmethod
    def from_camera(cls, *, camera_model: PinholeCameraModel, plane: Plane) -> Self:
        """
        :param camera_model: The camera, as calibrated for the color image.
        :param plane: The surface, in the camera's optical frame.
        :return: The rays of all its pixels.
        """
        up = np.asarray(plane.model[:3]) / np.linalg.norm(plane.model[:3])
        up = up * np.sign(plane.model[3])
        principal_point, resolution = (
            camera_model.principal_point,
            camera_model.resolution,
        )
        across = (np.arange(resolution.width) - float(principal_point.x)) * (
            up[0] / camera_model.focal_length_x
        )
        down = (np.arange(resolution.height) - float(principal_point.y)) * (
            up[1] / camera_model.focal_length_y
        )
        return cls(
            camera_height=float(plane.heights(points=np.zeros((1, 3)))[0]),
            descents=-np.add.outer(
                down.astype(np.float32), (across + up[2]).astype(np.float32)
            ),
        )

    def heights(self, *, depth: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """
        :param depth: How far away each pixel lies along the optical axis, in metres.
        :return: How far above the surface each pixel lies, in metres.
        """
        return self.camera_height - self.descents * depth

    def depth(self, *, heights: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """
        :param heights: How far above the surface each pixel is to lie, in metres.
        :return: How far away it lies along the optical axis then, in metres, or zero if
            its ray never comes down to the surface.
        """
        return np.divide(
            self.camera_height - heights,
            self.descents,
            out=np.zeros_like(heights),
            where=self.descents > 1e-6,
        )


# %% memory


@dataclass(kw_only=True, eq=False)
class SurfaceMemory:
    """
    A square picture of a surface from straight above, put together from what a camera
    saw of it from wherever it was.

    .. note::
       What lies on the surface is taken to be flat: something high is remembered shifted
       away from the camera.
    """

    world_T_surface: npt.NDArray[np.float64]
    """
    The pose of a frame in the middle of the picture, whose z-axis points up from the
    surface.
    """

    edge_length: float = 1.6
    """
    The length of each side of the picture, in metres.
    """

    cell_size: float = 0.002
    """
    The length of each side of the picture's pixels, in metres.
    """

    _color: npt.NDArray[np.uint8] = field(init=False, repr=False)
    """
    The color last seen of each cell.
    """

    _heights: npt.NDArray[np.float32] = field(init=False, repr=False)
    """
    How far above the surface each cell was last seen, in metres.
    """

    _is_known: npt.NDArray[np.uint8] = field(init=False, repr=False)
    """
    One for each cell that was ever seen, zero for the others.
    """

    def __post_init__(self) -> None:
        """
        Start without having seen anything.
        """
        shape = (self.cell_count, self.cell_count)
        self._color = np.zeros((*shape, 3), dtype=np.uint8)
        self._heights = np.zeros(shape, dtype=np.float32)
        self._is_known = np.zeros(shape, dtype=np.uint8)

    @classmethod
    def from_view(
        cls,
        *,
        world_T_surface: npt.NDArray[np.float64],
        camera_observation: CameraObservation,
    ) -> Self:
        """
        :param world_T_surface: The pose of any frame on the surface whose z-axis points
            up from it.
        :param camera_observation: The camera and where it was, with a pose.
        :return: An empty memory whose middle is what the camera looks at.
        """
        world_T_middle = world_T_surface.copy()
        world_T_middle[:3, 3] = cls._point_looked_at(
            world_T_surface=world_T_surface, camera_observation=camera_observation
        )
        return cls(world_T_surface=world_T_middle)

    @staticmethod
    def _point_looked_at(
        *,
        world_T_surface: npt.NDArray[np.float64],
        camera_observation: CameraObservation,
        shallowest_descent: float = 0.4,
    ) -> npt.NDArray[np.float64]:
        """
        :param world_T_surface: The pose of a frame on the surface.
        :param camera_observation: The camera and where it was, with a pose.
        :param shallowest_descent: How far down a line of sight is taken to lead at least
            on each metre, so that one along the surface ends nearby.
        :return: The point of the surface in the middle of the image, in the world.
        """
        world_T_camera = camera_observation.world_T_camera_or_raise().to_np()
        surface_point, up = world_T_surface[:3, 3], world_T_surface[:3, 2]
        eye, line_of_sight = world_T_camera[:3, 3], world_T_camera[:3, 2]
        descent = max(-line_of_sight @ up, shallowest_descent)
        end = eye + (eye - surface_point) @ up / descent * line_of_sight
        return end - (end - surface_point) @ up * up

    @property
    def cell_count(self) -> int:
        """
        How many cells the picture has along each side.
        """
        return round(self.edge_length / self.cell_size)

    def remember(
        self, *, picture: SurfacePicture, camera_observation: CameraObservation
    ) -> None:
        """
        Take in what the camera sees of the surface.

        :param picture: The camera's picture, known where nothing hides the surface.
        :param camera_observation: The camera and where it was, with a pose.
        """
        pixel_T_cell = self._homography(camera_observation=camera_observation)
        size = (self.cell_count, self.cell_count)
        nearest = cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST
        is_seen = cv2.warpPerspective(
            picture.is_known.astype(np.uint8), pixel_T_cell, size, flags=nearest
        )
        if not self._is_all_in_front_of_camera(pixel_T_cell=pixel_T_cell):
            is_seen &= self._is_in_front_of_camera(pixel_T_cell=pixel_T_cell)
        color = cv2.warpPerspective(
            picture.color,
            pixel_T_cell,
            size,
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        )
        heights = cv2.warpPerspective(
            picture.heights, pixel_T_cell, size, flags=nearest
        )
        cv2.copyTo(color, is_seen, self._color)
        cv2.copyTo(heights, is_seen, self._heights)
        self._is_known |= is_seen

    def recall(self, *, camera_observation: CameraObservation) -> SurfacePicture:
        """
        :param camera_observation: A camera and where it is, with a pose.
        :return: What the camera would see of the surface with nothing in front of it.
        """
        pixel_T_cell = self._homography(camera_observation=camera_observation)
        resolution = camera_observation.resolution
        size = (resolution.width, resolution.height)
        is_reachable = self._is_known
        if not self._is_all_in_front_of_camera(pixel_T_cell=pixel_T_cell):
            is_reachable = is_reachable & self._is_in_front_of_camera(
                pixel_T_cell=pixel_T_cell
            )
        return SurfacePicture(
            color=cv2.warpPerspective(
                self._color, pixel_T_cell, size, flags=cv2.INTER_LINEAR
            ),
            heights=cv2.warpPerspective(
                self._heights, pixel_T_cell, size, flags=cv2.INTER_NEAREST
            ),
            is_known=cv2.warpPerspective(
                is_reachable,
                pixel_T_cell,
                size,
                flags=cv2.INTER_NEAREST,
            ).astype(bool),
        )

    def covers_view(
        self,
        *,
        world_T_surface: npt.NDArray[np.float64],
        camera_observation: CameraObservation,
        height_tolerance: float = 0.02,
    ) -> bool:
        """
        :param world_T_surface: The pose of a frame on the surface the camera sees.
        :param camera_observation: The camera and where it was, with a pose.
        :param height_tolerance: How far apart the two surfaces may lie, in metres.
        :return: Whether the camera sees this surface, and looks at the inner half of the
            picture.
        """
        point = self._point_looked_at(
            world_T_surface=world_T_surface, camera_observation=camera_observation
        )
        x, y, height = self.world_T_surface[:3, :3].T @ (
            point - self.world_T_surface[:3, 3]
        )
        return (
            max(abs(x), abs(y)) < self.edge_length / 4
            and abs(height) < height_tolerance
        )

    def _homography(
        self, *, camera_observation: CameraObservation
    ) -> npt.NDArray[np.float64]:
        """
        :param camera_observation: A camera and where it is, with a pose.
        :return: The matrix taking the (column, row, 1) of a cell to the homogeneous pixel
            the camera sees it at.
        """
        surface_T_cell = np.array(
            [
                [self.cell_size, 0.0, -self.edge_length / 2],
                [0.0, self.cell_size, -self.edge_length / 2],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        camera_T_surface = (
            np.linalg.inv(camera_observation.world_T_camera_or_raise().to_np())
            @ self.world_T_surface
        )
        camera_model = camera_observation.effective_camera_model
        principal_point = camera_model.principal_point
        intrinsics = np.array(
            [
                [camera_model.focal_length_x, 0.0, float(principal_point.x)],
                [0.0, camera_model.focal_length_y, float(principal_point.y)],
                [0.0, 0.0, 1.0],
            ]
        )
        return intrinsics @ (camera_T_surface @ surface_T_cell)[:3]

    def _is_in_front_of_camera(
        self, *, pixel_T_cell: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.uint8]:
        """
        :param pixel_T_cell: The homography of a camera.
        :return: Which cells lie in front of the camera, by row and column, as ones.
        """
        cells = np.arange(self.cell_count)
        return (
            np.add.outer(pixel_T_cell[2, 1] * cells, pixel_T_cell[2, 0] * cells)
            + pixel_T_cell[2, 2]
            > 0
        ).astype(np.uint8)

    def _is_all_in_front_of_camera(
        self, *, pixel_T_cell: npt.NDArray[np.float64]
    ) -> bool:
        """
        :param pixel_T_cell: The homography of a camera.
        :return: Whether the whole picture lies in front of the camera, which it does if
            its corners do.
        """
        end = self.cell_count
        corners = np.array([[0, 0, 1], [end, 0, 1], [0, end, 1], [end, end, 1]])
        return bool((corners @ pixel_T_cell[2] > 0).all())


# %% the memory as a source of what is hidden


@dataclass(kw_only=True, eq=False)
class RememberedSurface(BackgroundSource):
    """
    Shows what the camera saw of the surface before something hid it.

    .. note::
       What moved while it was hidden is shown where it was before.
    """

    untrusted_margin: int = 10
    """
    How far around an obstruction pixels are not remembered, in color image pixels, as
    they may still show it.
    """

    _memory: SurfaceMemory | None = field(init=False, default=None, repr=False)
    """
    What was seen of the surface looked at so far.
    """

    def background(
        self,
        *,
        cas: CAS,
        plane: Plane,
        is_obstructed: npt.NDArray[np.bool_],
        world: World,
    ) -> BackgroundPicture:
        observation = cas.require_camera_observation()
        memory = self._memory_of_surface(plane=plane, camera_observation=observation)
        rays = SurfaceRays.from_camera(
            camera_model=observation.effective_camera_model, plane=plane
        )
        depth = RegisteredDepthImage.from_cas(cas=cas).depth_of_color_pixels()
        heights = rays.heights(depth=depth)
        # what the camera could not measure is taken to lie on the surface
        heights[depth == 0] = 0.0
        width = 2 * self.untrusted_margin + 1
        is_untrusted = cv2.dilate(
            is_obstructed.astype(np.uint8), np.ones((width, width), dtype=np.uint8)
        )
        memory.remember(
            picture=SurfacePicture(
                color=cas.color_image, heights=heights, is_known=is_untrusted == 0
            ),
            camera_observation=observation,
        )
        recalled = memory.recall(camera_observation=observation)
        return BackgroundPicture(
            color=recalled.color,
            depth=rays.depth(heights=recalled.heights),
            is_known=recalled.is_known,
        )

    def _memory_of_surface(
        self, *, plane: Plane, camera_observation: CameraObservation
    ) -> SurfaceMemory:
        """
        :param plane: The surface, in the camera's optical frame.
        :param camera_observation: The camera and where it was, with a pose.
        :return: The memory of the surface the camera looks at, an empty one if it looks
            at another surface or another part of it than before.
        """
        world_T_surface = (
            camera_observation.world_T_camera_or_raise().to_np()
            @ ClothEdgeAnnotator.surface_frame(plane=plane)
        )
        if self._memory is None or not self._memory.covers_view(
            world_T_surface=world_T_surface, camera_observation=camera_observation
        ):
            self._memory = SurfaceMemory.from_view(
                world_T_surface=world_T_surface, camera_observation=camera_observation
            )
        return self._memory
