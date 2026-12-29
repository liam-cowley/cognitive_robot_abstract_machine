"""
Tests for shifting the outline of a cloth until it fits what a camera sees of the cloth.
"""

from __future__ import annotations

import numpy as np
import pytest
from robokudo.annotators.laundry.cloth_outline_matcher import (
    ClothOutlineMatcher,
    OutlineMatch,
    ProjectedPoints,
)
from robokudo.types.cv import Rect
from typing_extensions import TYPE_CHECKING

from ..dataset.cloth_below_hand import ClothBelowHandScene

if TYPE_CHECKING:
    import numpy.typing as npt

# %% running the matcher


def match_in(
    *,
    scene: ClothBelowHandScene,
    off_by: tuple[float, float],
    is_cloth: npt.NDArray[np.bool_] | None = None,
    is_hidden: npt.NDArray[np.bool_] | None = None,
    start: tuple[float, float] = (0.0, 0.0),
) -> OutlineMatch | None:
    """
    :param scene: The cloth and the camera.
    :param off_by: How far the cloth was seen from where it lies, in metres.
    :param is_cloth: Which pixels are taken for the cloth, by default those showing it.
    :param is_hidden: Which pixels are taken to hide the cloth, by default none.
    :param start: The shift to search around, in metres.
    :return: How the matcher shifts the outline seen before.
    """
    if is_cloth is None:
        is_cloth = scene.color_image()[..., 0] == scene.cloth_gray_level
    if is_hidden is None:
        is_hidden = np.zeros_like(is_cloth)
    return ClothOutlineMatcher().match(
        outline=scene.cloth_seen_elsewhere(off_by=off_by).outline,
        is_cloth=is_cloth,
        is_hidden=is_hidden,
        camera_observation=scene.camera_observation(),
        start=np.array(start),
    )


@pytest.fixture
def straight_edge() -> ClothBelowHandScene:
    """
    :return: A cloth of which only one straight edge along the y-axis is in view.
    """
    return ClothBelowHandScene(cloth_corners=((-2.0, -2.0), (0.06, 2.0)))


# %% what the view leaves open


@pytest.mark.parametrize("start", [(0.0, 0.0), (0.0, 0.02)])
def test_a_straight_edge_tells_nothing_about_the_way_along_it(
    straight_edge: ClothBelowHandScene, start: tuple[float, float]
) -> None:
    """
    The outline moves across the edge only, and stays where it was along the edge.
    """
    match = match_in(scene=straight_edge, off_by=(0.02, 0.0), start=start)

    assert match.shift == pytest.approx([-0.02, start[1]], abs=straight_edge.pixel_size)


def test_an_edge_seen_again_does_not_move(straight_edge: ClothBelowHandScene) -> None:
    """
    Starting from the last match again and again, the outline does not creep away.
    """
    shift = np.zeros(2)
    for _ in range(5):
        shift = match_in(scene=straight_edge, off_by=(0.0, 0.0), start=shift).shift

    assert shift == pytest.approx([0.0, 0.0], abs=straight_edge.pixel_size)


# %% points out of view


def test_losing_sight_of_what_does_not_fit_is_no_better_fit() -> None:
    """
    A shift that takes a badly fitting part of the outline out of view is not preferred.
    """
    scene = ClothBelowHandScene(cloth_corners=((-2.0, -0.27), (0.06, 2.0)))
    is_cloth = scene.color_image()[..., 0] == scene.cloth_gray_level
    is_cloth[scene.image_size // 2 :] = is_cloth[scene.image_size // 2]

    match = match_in(scene=scene, off_by=(0.0, 0.0), is_cloth=is_cloth)

    assert match.shift == pytest.approx([0.0, 0.0], abs=scene.pixel_size)


def test_a_cloth_at_the_end_of_the_search_is_not_believed() -> None:
    """
    If the best shift is the farthest one searched, the cloth may lie even farther.
    """
    scene = ClothBelowHandScene()

    assert match_in(scene=scene, off_by=(0.045, 0.0)) is None


@pytest.mark.parametrize("is_all_cloth", [False, True])
def test_a_cloth_without_an_end_in_view_does_not_match(is_all_cloth: bool) -> None:
    """
    Neither an image without cloth nor one full of it shows where the cloth ends.
    """
    scene = ClothBelowHandScene()
    is_cloth = np.full((scene.image_size, scene.image_size), is_all_cloth)

    assert match_in(scene=scene, off_by=(0.0, 0.0), is_cloth=is_cloth) is None


def test_an_outline_out_of_view_does_not_match() -> None:
    """
    An outline expected where the camera does not look fits nothing.
    """
    assert match_in(scene=ClothBelowHandScene(), off_by=(3.0, 0.0)) is None


# %% how well it fits


def test_the_distance_is_measured_across_the_line_of_sight() -> None:
    """
    A camera looking onto the table at an angle finds the outlines closer to each other
    than they lie on the table, by the sine of that angle.
    """
    too_wide_by = 0.005
    viewing_angle = np.radians(45.0)
    scene = ClothBelowHandScene(table_depth=50, camera_tilt=np.pi / 2 - viewing_angle)
    middle = scene.image_size // 2
    y = float(scene.points_on_table()[middle, middle, 1])
    scene.cloth_corners = ((-2.0, y - 0.015), (2.0, y + 0.015))
    is_cloth = scene.color_image()[..., 0] == scene.cloth_gray_level
    scene.cloth_corners = (
        (-2.0, y - 0.015 - too_wide_by),
        (2.0, y + 0.015 + too_wide_by),
    )

    match = match_in(scene=scene, off_by=(0.0, 0.0), is_cloth=is_cloth)

    assert match.mean_distance == pytest.approx(
        too_wide_by * np.sin(viewing_angle), rel=0.15
    )


def test_what_a_finger_hides_does_not_spoil_the_fit() -> None:
    """
    The border between a finger and the cloth counts as the cloth's only if the finger
    is not known.
    """
    scene = ClothBelowHandScene(
        finger_region=Rect.from_corner_points(x1=140, y1=110, x2=300, y2=180)
    )

    known, unknown = (
        match_in(scene=scene, off_by=(0.0, 0.0), is_hidden=is_hidden)
        for is_hidden in (
            scene.finger_pixels(),
            np.zeros_like(scene.finger_pixels()),
        )
    )

    assert known.mean_distance < scene.pixel_size
    assert unknown is None or unknown.mean_distance > 2 * known.mean_distance


# %% points in the image


def test_points_are_seen_where_a_turned_camera_sees_them() -> None:
    """
    Position, tilt, turn and both focal lengths decide which pixel shows a point, and
    points behind the camera are not in the image.
    """
    scene = ClothBelowHandScene(
        camera_position=(0.3, -0.2), camera_tilt=0.4, camera_turn=0.7
    )
    observation = scene.camera_observation()
    model = observation.effective_camera_model
    model.focal_length_y = 2 * model.focal_length_x
    seen_from_camera = np.array([[0.05, -0.02, 0.2], [-0.1, 0.03, 0.4], [0.0, 0.0, -1]])
    world_T_camera = observation.world_T_camera.to_np()

    projected = ProjectedPoints.from_world_points(
        points=seen_from_camera @ world_T_camera[:3, :3].T + world_T_camera[:3, 3],
        camera_observation=observation,
        border=0,
    )

    middle = scene.image_size / 2
    assert projected.is_in_image.tolist() == [True, True, False]
    assert projected.pixels[:2] == pytest.approx(
        np.array([[middle + 25.0, middle - 20.0], [middle - 25.0, middle + 15.0]])
    )
    assert projected.distances == pytest.approx(seen_from_camera[:, 2])
