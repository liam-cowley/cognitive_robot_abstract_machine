"""
Tests for finding how far a cloth lies from where it was seen before, with a camera that
sees only one end of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from robokudo.annotators.laundry.cloth_shift import ClothShiftAnnotator
from robokudo.cas import CAS
from robokudo.types.cloth_edges import ClothEdgeAnnotation
from robokudo.types.cloth_shift import ClothShiftAnnotation
from robokudo.types.cv import Rect
from robokudo.types.obstruction import ObstructionAnnotation
from semantic_digital_twin.world import World

from ..dataset.annotator_pipeline import place_in_pipeline
from ..dataset.cloth_below_hand import BrightnessSegmenter, ClothBelowHandScene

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

    def __post_init__(self) -> None:
        """
        Put the annotator into a pipeline of its own.
        """
        self.segmenter = BrightnessSegmenter()
        self.annotator = ClothShiftAnnotator()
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


def pixel_size(*, scene: ClothBelowHandScene) -> float:
    """
    :return: How much of the table a pixel shows, in metres.
    """
    return scene.table_depth / 1000 / scene.camera_model.focal_length_x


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
        [-off_by[0], -off_by[1], 0.0], abs=pixel_size(scene=scene)
    )
    assert annotation.shift.reference_frame is scene.world_frame


def test_a_finger_on_the_edge_does_not_move_the_cloth(
    scene: ClothBelowHandScene,
) -> None:
    """
    Where a finger marked as an obstruction ends the view of the cloth, the cloth is not
    taken to end.
    """
    scene.finger_region = Rect.from_corner_points(x1=140, y1=120, x2=300, y2=170)
    cas = scene.cas()
    cas.annotations.append(ObstructionAnnotation(is_obstructed=scene.finger_pixels()))
    pipeline = ShiftPipeline(
        expected_cloth=scene.cloth_seen_elsewhere(off_by=(0.02, 0.02))
    )

    [annotation] = pipeline.shifts_in(cas=cas)

    assert annotation.shift.to_np()[:3] == pytest.approx(
        [-0.02, -0.02, 0.0], abs=pixel_size(scene=scene)
    )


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
        assert len(examples) > 0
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
        [-0.06, 0.0], abs=pixel_size(scene=scene)
    )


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


def test_a_cloth_of_another_shape_tells_no_shift(scene: ClothBelowHandScene) -> None:
    """
    An outline that fits the cloth in view nowhere gives no annotation.
    """
    expected_cloth = scene.cloth_seen_elsewhere(off_by=(0.0, 0.0))
    (left, near), (right, far) = scene.cloth_corners
    scene.cloth_corners = ((left, near + 0.08), (right, far))
    pipeline = ShiftPipeline(expected_cloth=expected_cloth)

    assert pipeline.shifts_in(cas=scene.cas()) == []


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
    end = middle + round(scene.cloth_corners[1][0] / pixel_size(scene=scene))
    assert drawn[middle, end - 1 : end + 2].any()
    assert not drawn[middle, end + 3 :].any()


# %% the segmenter


def test_creating_the_annotator_reads_no_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    The weights are read when the first image is segmented, so an annotator given
    another segmenter does not download them.
    """
    monkeypatch.chdir(tmp_path)

    ClothShiftAnnotator()

    assert list(tmp_path.iterdir()) == []
