"""
Shows what an obstruction hides as the semantic digital twin knows it.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import cv2
import numpy as np
from semantic_digital_twin.datastructures.camera_rendering import (
    BodyColorRenderingMode,
    OpticalAxisDepthMode,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Camera
from semantic_digital_twin.spatial_computations.raytracer import RayTracer
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.obstruction.background_source import (
    BackgroundPicture,
    BackgroundSource,
)
from robokudo.cas import CAS
from robokudo.types.annotation import Plane
from robokudo.types.camera import CameraObservation, RegisteredDepthImage

if TYPE_CHECKING:
    import numpy.typing as npt

# %% what the world holds behind an obstruction


@dataclass(kw_only=True, eq=False)
class WorldView:
    """
    What a camera would see of a world without its robots, pixel by pixel.
    """

    body_indices: npt.NDArray[np.int32]
    """
    The index of the body each pixel lies on, negative where there is none.
    """

    depth: npt.NDArray[np.float32]
    """
    How far away each pixel lies along the optical axis, in metres, zero where there is
    no body.
    """

    def enlarged(self, *, width: int, height: int) -> WorldView:
        """
        :param width: A number of columns.
        :param height: A number of rows.
        :return: The same view in that many pixels.
        """
        return WorldView(
            body_indices=cv2.resize(
                self.body_indices, (width, height), interpolation=cv2.INTER_NEAREST
            ),
            depth=cv2.resize(
                self.depth, (width, height), interpolation=cv2.INTER_NEAREST
            ),
        )


@dataclass(kw_only=True, eq=False)
class WorldBackground(BackgroundSource):
    """
    Shows the bodies of the semantic digital twin that lie behind an obstruction, such
    as the table and a cloth simulated on it, in the colors the camera sees them in
    beside it.
    """

    pixel_step: int = 3
    """
    How many color image pixels in a row and in a column share a ray into the world.
    """

    visible_ray_step: int = 4
    """
    Of how many rays in a row and in a column one is traced where nothing is obstructed,
    which only tells the colors of the bodies.
    """

    depth_tolerance: float = 0.03
    """
    How far the depth measured at a pixel may be from that of the body there for the
    pixel to tell the body's color, in metres.
    """

    _ray_tracer: RayTracer | None = field(init=False, default=None, repr=False)
    """
    Traces rays into the world last looked at.
    """

    def background(
        self,
        *,
        cas: CAS,
        plane: Plane,
        is_obstructed: npt.NDArray[np.bool_],
        world: World,
    ) -> BackgroundPicture:
        height, width = is_obstructed.shape
        view = self.view_without_robots(
            camera_observation=cas.require_camera_observation(),
            world=world,
            is_obstructed=is_obstructed,
        ).enlarged(width=width, height=height)
        measured = RegisteredDepthImage.from_cas(cas=cas).depth_of_color_pixels()
        shows_body = ~is_obstructed & (
            np.abs(measured - view.depth) < self.depth_tolerance
        )
        color = np.zeros_like(cas.color_image)
        for body_index in np.unique(view.body_indices[is_obstructed]):
            if body_index < 0:
                continue
            is_body = view.body_indices == body_index
            seen = cas.color_image[is_body & shows_body]
            color[is_body] = (
                np.median(seen, axis=0)
                if len(seen)
                else BodyColorRenderingMode.get_body_color(
                    body=world.kinematic_structure[int(body_index)]
                )[::-1]
            )
        return BackgroundPicture(
            color=color, depth=view.depth, is_known=view.body_indices >= 0
        )

    def view_without_robots(
        self,
        *,
        camera_observation: CameraObservation,
        world: World,
        is_obstructed: npt.NDArray[np.bool_],
    ) -> WorldView:
        """
        :param camera_observation: The camera and where it was, with a pose.
        :param world: The world to look into.
        :param is_obstructed: Which color image pixels need a ray each; of the others only
            some get one.
        :return: What the camera would see of the world without its robots, one pixel for
            each :attr:`pixel_step` color image pixels.
        """
        if self._ray_tracer is None or self._ray_tracer.world is not world:
            self._ray_tracer = RayTracer(world=world)
        camera_model = camera_observation.effective_camera_model.scaled(
            scale_x=1 / self.pixel_step, scale_y=1 / self.pixel_step
        )
        world_T_camera = camera_observation.world_T_camera_or_raise()
        rays = self._ray_tracer.create_camera_rays(
            camera_pose=HomogeneousTransformationMatrix3Dimensional(
                data=world_T_camera.to_np() @ Camera.optical_R_forward_view.to_np(),
                reference_frame=world_T_camera.reference_frame,
            ),
            camera_model=camera_model,
        )
        columns, rows = rays.pixel_coordinates.T
        is_needed = cv2.resize(
            is_obstructed.astype(np.uint8) * np.iinfo(np.uint8).max,
            (camera_model.resolution.width, camera_model.resolution.height),
            interpolation=cv2.INTER_AREA,
        )[rows, columns].astype(bool) | (
            (columns % self.visible_ray_step == 0) & (rows % self.visible_ray_step == 0)
        )
        origins = rays.origin_points[is_needed]
        directions = rays.direction_vectors[is_needed]
        pixels = rays.pixel_coordinates[is_needed]
        hits = self._ray_tracer.ray_test(
            origin_points=origins,
            target_points=origins + directions,
            multiple_hits=True,
        )
        robot_bodies = self._robot_bodies(world=world)
        hit_indices = np.array([body.index for body in hits.bodies], dtype=np.int32)
        is_background = np.array(
            [body not in robot_bodies for body in hits.bodies], dtype=bool
        )
        depths = OpticalAxisDepthMode().hit_depth(
            hit_points=np.asarray(hits.hit_points).reshape(-1, 3),
            ray_origins=origins[hits.ray_indices],
            ray_directions=directions[hits.ray_indices],
            world_T_camera=HomogeneousTransformationMatrix3Dimensional(
                self._ray_tracer.scene.camera_transform
            ),
        )
        usable = np.flatnonzero(is_background & (depths > 0))
        farthest_first = usable[np.argsort(-depths[usable])]
        columns, rows = pixels[hits.ray_indices[farthest_first]].T
        shape = (camera_model.resolution.height, camera_model.resolution.width)
        view = WorldView(
            body_indices=np.full(shape, -1, dtype=np.int32),
            depth=np.zeros(shape, dtype=np.float32),
        )
        # the last hit written to a pixel is the nearest
        view.body_indices[rows, columns] = hit_indices[farthest_first]
        view.depth[rows, columns] = depths[farthest_first]
        return view

    @staticmethod
    def _robot_bodies(*, world: World) -> set[Body]:
        """
        :param world: A world.
        :return: The bodies of all robots in it.
        """
        return {
            body
            for robot in world.get_semantic_annotations_by_type(
                semantic_annotation_type=AbstractRobot
            )
            for body in robot.bodies
        }
