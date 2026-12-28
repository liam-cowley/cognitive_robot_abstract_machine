"""
Tests for keeping the keypoints of a T-shirt while something hides it from the camera.
"""

from __future__ import annotations

import numpy as np
import pytest
from krrood_spatial_math.spatial_types import Point3Dimensional
from robokudo.annotators.laundry.tshirt_keypoint_tracking import (
    TShirtKeypointTrackingAnnotator,
)
from robokudo.cas import CAS
from robokudo.types.cv import Point2D
from robokudo.types.scene import ObjectHypothesis
from robokudo.types.tshirt_keypoints import (
    DetectedTShirtKeypoint,
    GarmentKeypoint,
    TShirtKeypointAnnotation,
    TShirtKeypointPosition,
)
from semantic_digital_twin.world import World

from ..dataset.annotator_pipeline import place_in_pipeline
from ..dataset.cloth_on_table import ClothOnTableScene

pytestmark = pytest.mark.usefixtures("annotator_output_buffer")

# %% frames of a cloth on a table


@pytest.fixture
def scene(perception_world: World) -> ClothOnTableScene:
    """
    :return: A cloth on a table seen from one metre above, posed in RoboKudo's world.
    """
    return ClothOnTableScene(world_frame=perception_world.root)


def cas_with_keypoint(
    *, scene: ClothOnTableScene, column: int | None, hand_distance: int | None = None
) -> CAS:
    """
    :param scene: The scene.
    :param column: Where in the middle row of the image a hem corner was found, or
        ``None`` if none was.
    :param hand_distance: How far from the camera a hand covers the whole image, in
        millimetres, zero if it is too close to be measured, or ``None`` for no hand.
    :return: A CAS holding the frame and a T-shirt with that keypoint.
    """
    cas = scene.cas()
    if hand_distance is not None:
        cas.depth_image = np.full_like(cas.depth_image, hand_distance)
    middle = scene.image_size // 2
    keypoints = []
    if column is not None:
        keypoints.append(
            DetectedTShirtKeypoint(
                pixel=Point2D(x=column, y=middle),
                position=TShirtKeypointPosition(
                    keypoint=GarmentKeypoint.WAIST_LEFT,
                    point=Point3Dimensional(
                        (column - middle) / scene.camera_model.focal_length_x,
                        0.0,
                        0.0,
                        reference_frame=scene.world_frame,
                    ),
                    confidence=0.9,
                ),
            )
        )
    hypothesis = ObjectHypothesis()
    hypothesis.annotations.append(TShirtKeypointAnnotation(keypoints=keypoints))
    cas.annotations.append(hypothesis)
    return cas


def keypoints_after(*, frames: list[CAS]) -> list[DetectedTShirtKeypoint]:
    """
    :param frames: Frames of the same T-shirt, one after another.
    :return: Its keypoints in the last one after the annotator ran on all of them.
    """
    annotator = TShirtKeypointTrackingAnnotator()
    place_in_pipeline(annotator, frames[0])
    for cas in frames:
        annotator.parent.cas = cas
        annotator.update()
    [hypothesis] = frames[-1].annotations
    [annotation] = hypothesis.annotations
    return annotation.keypoints


# %% keeping what is hidden


def test_a_keypoint_missing_in_a_frame_stays_where_it_was(
    scene: ClothOnTableScene,
) -> None:
    """
    A keypoint the detector does not find any more is still annotated.
    """
    [kept] = keypoints_after(
        frames=[
            cas_with_keypoint(scene=scene, column=60),
            cas_with_keypoint(scene=scene, column=None),
        ]
    )

    assert kept.position.keypoint is GarmentKeypoint.WAIST_LEFT
    assert (kept.pixel.x, kept.pixel.y) == (60, scene.image_size // 2)


@pytest.mark.parametrize("hand_distance", [500, 0])
def test_a_keypoint_found_on_something_in_front_is_not_believed(
    scene: ClothOnTableScene, hand_distance: int
) -> None:
    """
    What the detector finds on a hand over the cloth does not move the keypoint, even if
    the hand is too close to be measured.
    """
    [kept] = keypoints_after(
        frames=[
            cas_with_keypoint(scene=scene, column=60),
            cas_with_keypoint(scene=scene, column=62, hand_distance=hand_distance),
        ]
    )

    assert kept.pixel.x == 60


def test_a_visible_keypoint_is_followed(scene: ClothOnTableScene) -> None:
    """
    A keypoint that moved a little is annotated between its old and its new place.
    """
    [kept] = keypoints_after(
        frames=[
            cas_with_keypoint(scene=scene, column=60),
            cas_with_keypoint(scene=scene, column=62),
        ]
    )

    assert kept.pixel.x == 61
