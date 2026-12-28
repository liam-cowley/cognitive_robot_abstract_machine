"""
A synthetic camera frame of a cloth on a table that a robot's arm reaches over.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from robokudo.types.cv import Rect
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from .cloth_on_table import ClothOnTableScene

# %% the scene


@dataclass(kw_only=True)
class ArmOverClothScene(ClothOnTableScene):
    """
    A flat, square arm reaches between the camera and the middle of the image, over a
    part of the cloth.
    """

    arm_width: float = 0.2
    """
    The length of each side of the arm, in metres.
    """

    arm_distance: float = 0.5
    """
    How far below the camera the arm's upper face is, in metres.
    """

    arm_thickness: float = 0.05
    """
    How far the arm reaches down from its upper face, in metres.
    """

    arm_gray_level: int = 250
    """
    Brightness of the arm.
    """

    arm_is_in_view: bool = True
    """
    Whether the images show the arm.
    """

    arm_is_measured: bool = True
    """
    Whether the depth image holds the distance to the arm, which a camera can not
    measure to what is too close.
    """

    @property
    def arm_region(self) -> Rect:
        """
        The pixels the arm covers.
        """
        middle = self.image_size // 2
        half = round(
            self.camera_model.focal_length_x * self.arm_width / 2 / self.arm_distance
        )
        return Rect.from_corner_points(
            x1=middle - half, y1=middle - half, x2=middle + half, y2=middle + half
        )

    def color_image(self) -> npt.NDArray[np.uint8]:
        image = super().color_image()
        if self.arm_is_in_view:
            left, top, right, bottom = self.arm_region.get_corner_points()
            image[top:bottom, left:right] = self.arm_gray_level
        return image

    def depth_image(self) -> npt.NDArray[np.uint16]:
        depth = super().depth_image()
        if self.arm_is_in_view:
            left, top, right, bottom = self.arm_region.get_corner_points()
            depth[top:bottom, left:right] = (
                self.arm_distance * 1000 if self.arm_is_measured else 0
            )
        return depth

    def spawn_robot(self, *, world: World) -> MinimalRobot:
        """
        :param world: The world the camera is posed in, whose root is the scene's frame.
        :return: A robot consisting of the arm, out of the camera's view.
        """
        arm = Body(name=PrefixedName(name="arm"))
        arm.collision = ShapeCollection(
            shapes=[
                Box(
                    scale=Scale(
                        x=self.arm_width, y=self.arm_width, z=self.arm_thickness
                    )
                )
            ],
            reference_frame=arm,
        )
        with world.modify_world():
            world.add_connection(
                connection=Connection6DoF.create_with_dofs(
                    parent=world.root, child=arm, world=world
                )
            )
        robot = MinimalRobot.from_branch_in_world(branch_root=arm)
        self.move_arm(robot=robot, sideways=2.0)
        return robot

    def move_arm(self, *, robot: MinimalRobot, sideways: float = 0.0) -> None:
        """
        :param robot: The robot to move.
        :param sideways: How far beside its place in the images the arm goes, in metres.
        """
        world_frame = robot.root.parent_connection.parent
        robot.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=sideways,
                z=self.table_depth / 1000 - self.arm_distance - self.arm_thickness / 2,
                reference_frame=world_frame,
            )
        )
