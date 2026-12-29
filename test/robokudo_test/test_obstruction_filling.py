"""
Tests for finding what stands between the camera and a table, and for showing what it
hides.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pytest
from robokudo.annotators.obstruction.background_source import BackgroundSource
from robokudo.annotators.obstruction.obstruction_annotator import ObstructionAnnotator
from robokudo.annotators.obstruction.obstruction_filler import ObstructionFiller
from robokudo.annotators.obstruction.obstruction_finder import RobotFinder
from robokudo.annotators.obstruction.robot_silhouette import RobotSilhouette
from robokudo.annotators.obstruction.surface_memory import RememberedSurface
from robokudo.annotators.obstruction.world_background import WorldBackground
from robokudo.cas import CAS
from robokudo.exceptions import PlaneModelMissing, RobotMissing
from robokudo.types.annotation import Plane
from robokudo.types.cv import Rect
from semantic_digital_twin.world import World

from .dataset.annotator_pipeline import place_in_pipeline, update_in_pipeline
from .dataset.robot_arm_over_table import ArmOverClothScene
from .dataset.table_in_world import SquareTableInWorld

pytestmark = pytest.mark.usefixtures("annotator_output_buffer")

# %% fixtures and running the annotator


@pytest.fixture
def scene(perception_world: World) -> ArmOverClothScene:
    """
    :return: An arm over a cloth on a table, posed in RoboKudo's world.
    """
    return ArmOverClothScene(world_frame=perception_world.root)


def cas_with_table(*, scene: ArmOverClothScene) -> CAS:
    """
    :return: A CAS holding the scene and the table's plane.
    """
    cas = scene.cas()
    cas.annotations.append(Plane(model=[0.0, 0.0, 1.0, -scene.table_depth / 1000]))
    return cas


@dataclass(kw_only=True)
class FillingPipeline:
    """
    Finds the robot in one camera frame after another, and replaces it.
    """

    world: World
    """
    The world holding the robot.
    """

    sources: list[BackgroundSource]
    """
    Where to get what the robot hides from.
    """

    def __post_init__(self) -> None:
        """
        Put the annotators into pipelines of their own.
        """
        self.annotators = [ObstructionAnnotator(), ObstructionFiller()]
        self.annotators[1].descriptor.parameters.background_sources = self.sources
        for annotator in self.annotators:
            place_in_pipeline(annotator, CAS(), world=self.world)

    def process(self, *, cas: CAS) -> None:
        """
        :param cas: The CAS holding a camera frame, whose images are changed.
        """
        for annotator in self.annotators:
            annotator.parent.cas = cas
            annotator.update()


def inside(*, image: np.ndarray, region: Rect, margin: int = 0) -> np.ndarray:
    """
    :param image: An image.
    :param region: A region of it.
    :param margin: How many pixels at the border of the region to leave out.
    :return: The pixels in the region.
    """
    left, top, right, bottom = region.get_corner_points()
    return image[top + margin : bottom - margin, left + margin : right - margin]


# %% the silhouette


def test_the_silhouette_covers_where_the_robot_is(
    scene: ArmOverClothScene, perception_world: World
) -> None:
    """
    An arm between the camera and the table covers the pixels its upper face is seen at.
    """
    robot = scene.spawn_robot(world=perception_world)
    scene.move_arm(robot=robot)

    covered = RobotSilhouette(robot=robot).covered_pixels(
        camera_observation=scene.camera_observation()
    )

    expected = np.zeros_like(covered)
    inside(image=expected, region=scene.arm_region)[:] = True
    assert np.count_nonzero(covered != expected) <= 2 * (
        scene.arm_region.width + scene.arm_region.height
    )
    assert inside(image=covered, region=scene.arm_region, margin=1).all()


def test_what_surrounds_the_camera_is_not_part_of_the_silhouette(
    scene: ArmOverClothScene, perception_world: World
) -> None:
    """
    A part of the robot right in front of the lens, like the camera's own housing,
    covers nothing.
    """
    robot = scene.spawn_robot(world=perception_world)
    scene.move_arm(robot=robot)

    covered = RobotSilhouette(robot=robot, nearest_distance=0.6).covered_pixels(
        camera_observation=scene.camera_observation()
    )

    assert not covered.any()


def test_the_finder_searches_the_robot_from_its_nearest_distance_on(
    scene: ArmOverClothScene, perception_world: World
) -> None:
    """
    An arm nearer than that is not found, also if the distance is changed later on.
    """
    robot = scene.spawn_robot(world=perception_world)
    scene.move_arm(robot=robot)
    finder = RobotFinder(margin=0, nearest_distance=0.6)

    assert not finder.obstructed_pixels(cas=scene.cas(), world=perception_world).any()

    finder.nearest_distance = 0.1

    is_found = finder.obstructed_pixels(cas=scene.cas(), world=perception_world)
    assert inside(image=is_found, region=scene.arm_region, margin=1).all()


# %% filling in what the camera remembers


@pytest.mark.parametrize("arm_is_measured", [True, False])
@pytest.mark.parametrize("sideways", [0.0, 0.03])
def test_the_images_show_what_was_seen_before_the_robot_hid_it(
    scene: ArmOverClothScene,
    perception_world: World,
    arm_is_measured: bool,
    sideways: float,
) -> None:
    """
    An arm reaching over a cloth seen before leaves both images as they were without it,
    even where it is too close to be measured or a little beside where its joints put
    it.
    """
    robot = scene.spawn_robot(world=perception_world)
    pipeline = FillingPipeline(world=perception_world, sources=[RememberedSurface()])
    without_arm = replace(scene, arm_is_in_view=False)
    pipeline.process(cas=cas_with_table(scene=without_arm))

    scene.move_arm(robot=robot, sideways=sideways)
    cas = cas_with_table(scene=replace(scene, arm_is_measured=arm_is_measured))
    pipeline.process(cas=cas)

    color_difference = np.abs(cas.color_image.astype(int) - without_arm.color_image())
    depth_difference = np.abs(cas.depth_image.astype(int) - without_arm.depth_image())
    edge = 2 * (without_arm.cloth_region.width + without_arm.cloth_region.height)
    assert np.count_nonzero(color_difference.max(axis=2) > 5) <= edge
    assert np.count_nonzero(depth_difference > 5) <= edge


def test_the_robot_stays_where_nothing_was_seen_before(
    scene: ArmOverClothScene, perception_world: World
) -> None:
    """
    Nothing is made up for a place the camera never saw without the robot.
    """
    scene.move_arm(robot=scene.spawn_robot(world=perception_world))
    cas = cas_with_table(scene=scene)

    FillingPipeline(world=perception_world, sources=[RememberedSurface()]).process(
        cas=cas
    )

    np.testing.assert_array_equal(cas.color_image, scene.color_image())
    np.testing.assert_array_equal(cas.depth_image, scene.depth_image())


def test_something_far_from_the_robot_is_kept(
    scene: ArmOverClothScene, perception_world: World
) -> None:
    """
    What newly stands on the table where the robot is not stays in the images.
    """
    scene.spawn_robot(world=perception_world)
    pipeline = FillingPipeline(world=perception_world, sources=[RememberedSurface()])
    pipeline.process(cas=cas_with_table(scene=replace(scene, arm_is_in_view=False)))

    cas = cas_with_table(scene=scene)
    pipeline.process(cas=cas)

    np.testing.assert_array_equal(cas.color_image, scene.color_image())


def test_the_border_of_an_obstruction_is_not_remembered(
    scene: ArmOverClothScene, perception_world: World
) -> None:
    """
    Pixels right beside what was found may still show it, as when it moves, and are not
    taken for the surface.
    """
    surface = RememberedSurface(untrusted_margin=8)
    narrow = np.zeros((scene.image_size, scene.image_size), dtype=bool)
    inside(image=narrow, region=scene.arm_region, margin=5)[:] = True
    cas = cas_with_table(scene=scene)
    [table] = cas.annotations

    background = surface.background(
        cas=cas, plane=table, is_obstructed=narrow, world=perception_world
    )

    assert not inside(image=background.is_known, region=scene.arm_region).any()
    left, top, _, _ = scene.arm_region.get_corner_points()
    assert background.is_known[top, left - 2 * surface.untrusted_margin]


def test_a_table_at_another_height_is_not_filled_from_the_first(
    scene: ArmOverClothScene, perception_world: World
) -> None:
    """
    What was seen of one surface is not shown on another.
    """
    robot = scene.spawn_robot(world=perception_world)
    pipeline = FillingPipeline(world=perception_world, sources=[RememberedSurface()])
    pipeline.process(cas=cas_with_table(scene=replace(scene, arm_is_in_view=False)))

    scene.move_arm(robot=robot)
    lower_table = replace(scene, table_depth=1200)
    cas = cas_with_table(scene=lower_table)
    cas.camera_observation = scene.camera_observation()
    pipeline.process(cas=cas)

    np.testing.assert_array_equal(cas.color_image, lower_table.color_image())


# %% filling in what the world holds


def test_a_table_never_seen_is_shown_as_the_world_holds_it(
    scene: ArmOverClothScene, perception_world: World
) -> None:
    """
    What the robot hid from the start is shown at the depth of the table in the world
    and in the color the camera sees beside the robot.
    """
    bare_table = replace(
        scene, cloth_region=Rect.from_corner_points(x1=0, y1=0, x2=0, y2=0)
    )
    scene.move_arm(robot=scene.spawn_robot(world=perception_world))
    SquareTableInWorld(center_x=0.0, center_y=0.0, edge_length=3.0).spawn(
        world=perception_world
    )
    cas = cas_with_table(scene=bare_table)

    FillingPipeline(world=perception_world, sources=[WorldBackground()]).process(
        cas=cas
    )

    np.testing.assert_array_equal(cas.color_image, bare_table.table_image())
    np.testing.assert_allclose(cas.depth_image, bare_table.table_depth_image(), atol=1)


def test_what_neither_source_knows_is_not_made_up(
    scene: ArmOverClothScene, perception_world: World
) -> None:
    """
    Where neither the world nor the memory knows what is hidden, the robot stays.
    """
    scene.move_arm(robot=scene.spawn_robot(world=perception_world))
    cas = cas_with_table(scene=scene)

    FillingPipeline(
        world=perception_world, sources=[RememberedSurface(), WorldBackground()]
    ).process(cas=cas)

    np.testing.assert_array_equal(cas.color_image, scene.color_image())


# %% what is required


def test_filling_requires_a_surface(
    scene: ArmOverClothScene, perception_world: World
) -> None:
    """
    Without a plane there is nothing to remember the pictures on.
    """
    scene.spawn_robot(world=perception_world)

    with pytest.raises(PlaneModelMissing):
        update_in_pipeline(ObstructionFiller(), scene.cas(), world=perception_world)


def test_finding_the_robot_requires_a_robot(
    scene: ArmOverClothScene, perception_world: World
) -> None:
    """
    A world without a robot, as one RoboKudo did not join, is refused.
    """
    with pytest.raises(RobotMissing):
        update_in_pipeline(
            ObstructionAnnotator(), cas_with_table(scene=scene), world=perception_world
        )
