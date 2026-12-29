"""
Tests for finding how far a cloth lies from where it was seen before, with a camera that
sees only one end of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pytest
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from robokudo.annotators.laundry.cloth_shift import ClothShiftAnnotator
from robokudo.cas import CAS
from robokudo.types.cloth_shift import ClothShiftAnnotation
from robokudo.types.cv import Rect
from robokudo.types.obstruction import ObstructionAnnotation
from typing_extensions import TYPE_CHECKING

from ..dataset.annotator_pipeline import place_in_pipeline
from ..dataset.cloth_below_hand import BrightnessSegmenter, ClothBelowHandScene

if TYPE_CHECKING:
    from robokudo.types.cloth_edges import ClothEdgeAnnotation
    from semantic_digital_twin.world import World

pytestmark = pytest.mark.usefixtures("annotator_output_buffer")

# %% fixtures and running the annotator


@pytest.fixture
def scene(perception_world: World) -> ClothBelowHandScene:
    """
    :return: The end of a cloth below the hand, posed in RoboKudo's world.
    """
    return ClothBelowHandScene(world_frame=perception_world.root)


@dataclass(kw_only=True)
class ShiftPipeline:
    """
    Compares one camera frame after another with a cloth seen before.
    """

    expected_cloth: ClothEdgeAnnotation | None
    """
    The cloth seen before, if any.
    """

    segmenter: BrightnessSegmenter = field(default_factory=BrightnessSegmenter)
    """
    Tells the cloth from the table.
    """

    annotator: ClothShiftAnnotator = field(
        init=False, default_factory=ClothShiftAnnotator
    )
    """
    The annotator tested.
    """

    def __post_init__(self) -> None:
        """
        Put the annotator into a pipeline of its own.
        """
        self.annotator.descriptor.parameters.segmenter = self.segmenter
        place_in_pipeline(self.annotator, CAS())
        if self.expected_cloth is not None:
            self.annotator.expect_cloth(cloth=self.expected_cloth)

    def shifts_in(self, *, cas: CAS) -> list[ClothShiftAnnotation]:
        """
        :param cas: The CAS holding a camera frame.
        :return: The shifts annotated in it.
        """
        self.annotator.parent.cas = cas
        self.annotator.update()
        return cas.filter_annotations_by_type(type_to_include=ClothShiftAnnotation)


# %% the shift


@pytest.mark.parametrize("off_by", [(0.0, 0.0), (0.02, -0.03), (-0.03, 0.015)])
def test_the_shift_leads_back_to_where_the_cloth_lies(
    scene: ClothBelowHandScene, off_by: tuple[float, float]
) -> None:
    """
    However the cloth was misplaced, the shift takes it to within a pixel of where the
    camera sees it, although its other end is out of view.
    """
    pipeline = ShiftPipeline(expected_cloth=scene.cloth_seen_elsewhere(off_by=off_by))

    [annotation] = pipeline.shifts_in(cas=scene.cas())

    assert annotation.shift.to_np()[:3] == pytest.approx(
        [-off_by[0], -off_by[1], 0.0], abs=scene.pixel_size
    )
    assert annotation.shift.reference_frame is scene.world_frame
    assert annotation.source == ClothShiftAnnotator.get_class_name()
    assert annotation.mean_distance < scene.pixel_size


def test_a_tilted_and_turned_camera_tells_the_same_shift(
    scene: ClothBelowHandScene,
) -> None:
    """
    The shift is told in the world, whichever way the hand holds the camera.
    """
    scene.camera_position = (0.02, -0.03)
    scene.camera_tilt = math.radians(25.0)
    scene.camera_turn = math.radians(110.0)
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.02, -0.015))
    )

    [annotation] = pipeline.shifts_in(cas=scene.cas())

    assert annotation.shift.to_np()[:3] == pytest.approx(
        [-0.02, 0.015, 0.0], abs=1.5 * scene.pixel_size
    )


def test_a_finger_on_the_edge_does_not_move_the_cloth(
    scene: ClothBelowHandScene,
) -> None:
    """
    Where a finger marked as an obstruction ends the view of the cloth, the cloth is not
    taken to end, and the rest fits as if there was no finger.
    """
    scene.finger_region = Rect.from_corner_points(x1=140, y1=100, x2=300, y2=180)
    cas = scene.cas()
    cas.annotations.append(ObstructionAnnotation(is_obstructed=scene.finger_pixels()))
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.02, 0.02))
    )

    [annotation] = pipeline.shifts_in(cas=cas)

    assert annotation.shift.to_np()[:3] == pytest.approx(
        [-0.02, -0.02, 0.0], abs=scene.pixel_size
    )
    cas = scene.cas()
    cas.annotations.append(ObstructionAnnotation(is_obstructed=scene.finger_pixels()))
    [seen_again] = pipeline.shifts_in(cas=cas)
    assert seen_again.mean_distance < scene.pixel_size


def test_all_obstructions_count(scene: ClothBelowHandScene) -> None:
    """
    Two annotations of a half of the finger each are as good as one of the whole.
    """
    scene.finger_region = Rect.from_corner_points(x1=140, y1=100, x2=300, y2=180)
    cas = scene.cas()
    is_upper = np.arange(scene.image_size)[:, np.newaxis] < 140
    for is_half in (is_upper, ~is_upper):
        cas.annotations.append(
            ObstructionAnnotation(is_obstructed=scene.finger_pixels() & is_half)
        )
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.02, 0.02))
    )

    [annotation] = pipeline.shifts_in(cas=cas)

    assert annotation.shift.to_np()[:2] == pytest.approx(
        [-0.02, -0.02], abs=scene.pixel_size
    )


def test_examples_are_right_as_far_as_the_cloth_is_searched(
    scene: ClothBelowHandScene,
) -> None:
    """
    An example is at least as far from the expected outline as the cloth may have moved.
    """
    expected_cloth = scene.cloth_seen_elsewhere(off_by=(0.0, 0.0))
    pipeline = ShiftPipeline(expected_cloth=expected_cloth)

    pipeline.shifts_in(cas=scene.cas())

    farthest_shift = pipeline.annotator.descriptor.parameters.matcher.farthest_shift
    for [examples] in (
        pipeline.segmenter.examples_on_cloth,
        pipeline.segmenter.examples_beside_cloth,
    ):
        columns, rows = examples.astype(int).T
        points = scene.points_on_table()[rows, columns]
        to_outline = np.linalg.norm(
            points[:, np.newaxis] - expected_cloth.outline[np.newaxis, :, :2], axis=2
        ).min(axis=1)
        assert (to_outline > farthest_shift).all()


def test_examples_are_not_taken_from_a_finger(scene: ClothBelowHandScene) -> None:
    """
    The segmenter is told of pixels of the cloth and of the table, none of them hidden.
    """
    scene.finger_region = Rect.from_corner_points(x1=100, y1=120, x2=300, y2=170)
    cas = scene.cas()
    cas.annotations.append(ObstructionAnnotation(is_obstructed=scene.finger_pixels()))
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.0, 0.0))
    )

    pipeline.shifts_in(cas=cas)

    image = scene.color_image()[..., 0]
    for [examples], gray_level in (
        (pipeline.segmenter.examples_on_cloth, scene.cloth_gray_level),
        (pipeline.segmenter.examples_beside_cloth, scene.table_gray_level),
    ):
        columns, rows = examples.astype(int).T
        assert len(examples) == pipeline.annotator.descriptor.parameters.example_count
        assert (image[rows, columns] == gray_level).all()


def test_the_cloth_is_followed_further_than_one_search_reaches(
    scene: ClothBelowHandScene,
) -> None:
    """
    Each frame is searched around the shift found in the one before.
    """
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.03, 0.0))
    )
    pipeline.shifts_in(cas=scene.cas())
    (left, near), (right, far) = scene.cloth_corners
    scene.cloth_corners = ((left - 0.03, near), (right - 0.03, far))

    [annotation] = pipeline.shifts_in(cas=scene.cas())

    assert annotation.shift.to_np()[:2] == pytest.approx(
        [-0.06, 0.0], abs=scene.pixel_size
    )


def test_a_frame_that_tells_nothing_does_not_lead_astray(
    scene: ClothBelowHandScene,
) -> None:
    """
    After a frame without a shift the search goes on around the last one believed.
    """
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.03, 0.0))
    )
    pipeline.shifts_in(cas=scene.cas())
    (left, near), (right, far) = scene.cloth_corners
    scene.cloth_corners = ((left, near + 0.08), (right + 0.03, far))
    assert pipeline.shifts_in(cas=scene.cas()) == []
    scene.cloth_corners = ((left - 0.03, near), (right - 0.03, far))

    [annotation] = pipeline.shifts_in(cas=scene.cas())

    assert annotation.shift.to_np()[:2] == pytest.approx(
        [-0.06, 0.0], abs=scene.pixel_size
    )


def test_a_cloth_far_from_the_expected_one_is_not_believed(
    scene: ClothBelowHandScene,
) -> None:
    """
    However slowly the shift grows, it ends at the greatest one allowed.
    """
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.03, 0.0))
    )
    pipeline.annotator.descriptor.parameters.greatest_shift = 0.05
    [_] = pipeline.shifts_in(cas=scene.cas())
    (left, near), (right, far) = scene.cloth_corners
    scene.cloth_corners = ((left - 0.03, near), (right - 0.03, far))

    assert pipeline.shifts_in(cas=scene.cas()) == []


def test_another_cloth_is_searched_where_it_is_expected(
    scene: ClothBelowHandScene,
) -> None:
    """
    The shift of the cloth expected before does not count for the next one.
    """
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.03, 0.0))
    )
    pipeline.shifts_in(cas=scene.cas())
    pipeline.annotator.expect_cloth(
        cloth=scene.cloth_seen_elsewhere(off_by=(-0.03, 0.0))
    )

    [annotation] = pipeline.shifts_in(cas=scene.cas())

    assert annotation.shift.to_np()[:2] == pytest.approx(
        [0.03, 0.0], abs=scene.pixel_size
    )


# %% what the first camera could not see


def test_where_something_hid_the_cloth_it_is_not_taken_to_end(
    scene: ClothBelowHandScene,
) -> None:
    """
    An arm hid the cloth's right end from the camera that saw it as a whole, so only the
    other edges count, and nothing beyond that end is called table.
    """
    (left, near), (right, far) = scene.cloth_corners
    scene.cloth_corners = ((left, near), (right - 0.05, far))
    expected_cloth = scene.cloth_seen_elsewhere(off_by=(0.0, 0.02))
    ends_at_arm = expected_cloth.outline[:, 0] > right - 0.05 - 1e-6
    expected_cloth.hidden_outline = expected_cloth.outline[ends_at_arm]
    scene.cloth_corners = ((left, near), (right, far))
    pipeline = ShiftPipeline(expected_cloth=expected_cloth)

    [annotation] = pipeline.shifts_in(cas=scene.cas())

    assert annotation.shift.to_np()[:2] == pytest.approx(
        [0.0, -0.02], abs=scene.pixel_size
    )
    [examples] = pipeline.segmenter.examples_beside_cloth
    columns, rows = examples.astype(int).T
    points = scene.points_on_table()[rows, columns]
    is_beyond_arm = (
        (points[:, 0] > right - 0.05) & (points[:, 1] > near) & (points[:, 1] < far)
    )
    assert not is_beyond_arm.any()


# %% frames that tell nothing


def test_nothing_is_annotated_before_a_cloth_is_expected(
    scene: ClothBelowHandScene,
) -> None:
    """
    Without a cloth to compare with there is no shift.
    """
    assert ShiftPipeline(expected_cloth=None).shifts_in(cas=scene.cas()) == []


def test_a_flat_view_tells_no_shift(scene: ClothBelowHandScene) -> None:
    """
    A camera looking along the table instead of onto it gives no annotation.
    """
    cas = scene.cas()
    cas.camera_observation = cas.camera_observation.copy_with_world_T_camera(
        world_T_camera=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            y=-0.3,
            z=0.05,
            roll=-math.pi / 2,
            reference_frame=scene.world_frame,
            child_frame=cas.camera_observation.camera.root,
        )
    )
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.0, 0.0))
    )

    assert pipeline.shifts_in(cas=cas) == []
    assert pipeline.segmenter.examples_on_cloth == []


@pytest.mark.parametrize(["steeper_by", "shift_count"], [(-0.05, 0), (0.05, 1)])
def test_the_least_viewing_angle_decides(
    scene: ClothBelowHandScene, steeper_by: float, shift_count: int
) -> None:
    """
    The same frame is used or not, depending on how steeply the camera has to look.
    """
    scene.camera_tilt = math.radians(20.0)
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.0, 0.0))
    )
    parameters = pipeline.annotator.descriptor.parameters
    parameters.least_viewing_angle = 0.0
    [_] = pipeline.shifts_in(cas=scene.cas())
    outline = pipeline.expected_cloth.outline
    camera = scene.camera_observation().world_T_camera.to_np()
    towards = outline - camera[:3, 3]
    towards /= np.linalg.norm(towards, axis=1)[:, np.newaxis]
    nearest = towards[(towards @ camera[:3, 2]).argmax()]
    parameters.least_viewing_angle = float(np.arcsin(-nearest[2])) - steeper_by

    assert len(pipeline.shifts_in(cas=scene.cas())) == shift_count


def test_an_outline_out_of_view_tells_no_shift(scene: ClothBelowHandScene) -> None:
    """
    If the cloth is expected where the camera does not look, nothing is segmented.
    """
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(3.0, 0.0))
    )

    assert pipeline.shifts_in(cas=scene.cas()) == []
    assert pipeline.segmenter.examples_on_cloth == []


def test_a_hidden_cloth_tells_no_shift(scene: ClothBelowHandScene) -> None:
    """
    Without any pixel sure to show the cloth, nothing is segmented.
    """
    scene.finger_region = Rect.from_corner_points(x1=0, y1=0, x2=200, y2=300)
    cas = scene.cas()
    cas.annotations.append(ObstructionAnnotation(is_obstructed=scene.finger_pixels()))
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.0, 0.0))
    )

    assert pipeline.shifts_in(cas=cas) == []
    assert pipeline.segmenter.examples_on_cloth == []


def test_a_cloth_of_another_shape_tells_no_shift(scene: ClothBelowHandScene) -> None:
    """
    An outline that fits the cloth in view nowhere gives no annotation.
    """
    expected_cloth = scene.cloth_seen_elsewhere(off_by=(0.0, 0.0))
    (left, near), (right, far) = scene.cloth_corners
    scene.cloth_corners = ((left, near + 0.08), (right, far))
    pipeline = ShiftPipeline(expected_cloth=expected_cloth)

    assert pipeline.shifts_in(cas=scene.cas()) == []


# %% the drawn outline


def test_the_outline_is_drawn_where_the_cloth_lies(
    scene: ClothBelowHandScene,
) -> None:
    """
    The color image output shows the shifted outline along the cloth's visible end.
    """
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.02, 0.0))
    )
    pipeline.shifts_in(cas=scene.cas())

    image = pipeline.annotator.get_annotator_output_struct().image
    red, green, blue = ClothShiftAnnotator.outline_color.to_red_green_blue()
    drawn = (image == np.array([blue, green, red]) * np.iinfo(np.uint8).max).all(axis=2)
    middle = scene.image_size // 2
    end = middle + round(scene.cloth_corners[1][0] / scene.pixel_size)
    assert drawn[middle, end - 1 : end + 2].any()
    assert not drawn[middle, end + 3 :].any()


def test_drawing_leaves_the_color_image_as_it_is(scene: ClothBelowHandScene) -> None:
    """
    Annotators that run later get the picture without the outline.
    """
    cas = scene.cas()

    ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.0, 0.0))
    ).shifts_in(cas=cas)

    assert np.array_equal(cas.color_image, scene.color_image())


def test_no_outline_is_drawn_without_a_shift(scene: ClothBelowHandScene) -> None:
    """
    A frame that tells no shift is shown as the camera took it.
    """
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(3.0, 0.0))
    )
    pipeline.shifts_in(cas=scene.cas())

    image = pipeline.annotator.get_annotator_output_struct().image
    assert np.array_equal(image, scene.color_image())
