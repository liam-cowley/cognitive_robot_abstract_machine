"""
Tests for keeping the keypoints of a garment where they were when a frame hides or
mistakes them.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from robokudo.annotators.laundry.keypoint_tracker import (
    KeypointTracker,
    SightingOutcome,
)
from robokudo.types.tshirt_keypoints import GarmentKeypoint

# %% a hem lying flat


def hem(
    *, shift: float = 0.0, length: float = 0.4
) -> dict[GarmentKeypoint, npt.NDArray[np.float64]]:
    """
    :param shift: How far the hem was pulled along the x-axis, in metres.
    :param length: How long the hem is, in metres.
    :return: Where both corners of the hem lie.
    """
    return {
        GarmentKeypoint.WAIST_LEFT: np.array([shift, 0.0, 0.8]),
        GarmentKeypoint.WAIST_RIGHT: np.array([shift, length, 0.8]),
    }


@pytest.fixture
def tracker() -> KeypointTracker:
    """
    :return: A tracker that saw the hem once, at time zero.
    """
    tracker = KeypointTracker()
    tracker.update(positions=hem(), time=0.0)
    return tracker


# %% following


def test_a_keypoint_is_taken_where_it_is_first_seen(tracker: KeypointTracker) -> None:
    """
    The first frame says where a keypoint lies.
    """
    np.testing.assert_allclose(
        tracker.tracks[GarmentKeypoint.WAIST_LEFT].position,
        hem()[GarmentKeypoint.WAIST_LEFT],
    )


def test_a_keypoint_follows_cloth_that_slides(tracker: KeypointTracker) -> None:
    """
    A position close by moves the kept one part of the way there.
    """
    outcomes = tracker.update(positions=hem(shift=0.02), time=0.25)

    assert outcomes[GarmentKeypoint.WAIST_LEFT] is SightingOutcome.FOLLOWED
    assert tracker.tracks[GarmentKeypoint.WAIST_LEFT].position[0] == pytest.approx(
        0.02 * tracker.following_share
    )


def test_a_hidden_keypoint_moves_along_with_its_partner(
    tracker: KeypointTracker,
) -> None:
    """
    The corner behind the arm goes where the visible corner of the same hem pulls it.
    """
    tracker.update(
        positions={
            GarmentKeypoint.WAIST_LEFT: hem(shift=0.02)[GarmentKeypoint.WAIST_LEFT]
        },
        time=0.25,
    )

    np.testing.assert_allclose(
        tracker.tracks[GarmentKeypoint.WAIST_RIGHT].position
        - hem()[GarmentKeypoint.WAIST_RIGHT],
        tracker.tracks[GarmentKeypoint.WAIST_LEFT].position
        - hem()[GarmentKeypoint.WAIST_LEFT],
    )


# %% mistakes


def test_a_single_jump_is_turned_down(tracker: KeypointTracker) -> None:
    """
    The old position is kept when the new one differs too much.
    """
    outcomes = tracker.update(positions=hem(shift=0.1), time=0.25)

    assert outcomes[GarmentKeypoint.WAIST_LEFT] is SightingOutcome.TURNED_DOWN
    np.testing.assert_allclose(
        tracker.tracks[GarmentKeypoint.WAIST_LEFT].position,
        hem()[GarmentKeypoint.WAIST_LEFT],
    )


def test_a_place_several_frames_agree_on_is_believed(tracker: KeypointTracker) -> None:
    """
    Cloth that was pulled away quickly is found again.
    """
    times = 0.1 * np.arange(1, tracker.agreeing_frame_count + 1)

    outcomes = [
        tracker.update(positions=hem(shift=0.1), time=time)[GarmentKeypoint.WAIST_LEFT]
        for time in times
    ]

    assert outcomes[:-1] == [SightingOutcome.TURNED_DOWN] * (len(times) - 1)
    assert outcomes[-1] is SightingOutcome.MOVED
    np.testing.assert_allclose(
        tracker.tracks[GarmentKeypoint.WAIST_LEFT].position,
        hem(shift=0.1)[GarmentKeypoint.WAIST_LEFT],
    )


def test_a_repeated_mistake_that_stretches_the_hem_is_never_believed(
    tracker: KeypointTracker,
) -> None:
    """
    A sleeve taken for a hem corner again and again is told by its distance from the
    other corner.
    """
    sleeve = hem()[GarmentKeypoint.WAIST_LEFT] - [0.0, 0.1, 0.0]

    outcomes = [
        tracker.update(
            positions={
                GarmentKeypoint.WAIST_LEFT: sleeve,
                GarmentKeypoint.WAIST_RIGHT: hem()[GarmentKeypoint.WAIST_RIGHT],
            },
            time=time,
        )[GarmentKeypoint.WAIST_LEFT]
        for time in 0.1 * np.arange(1, 3 * tracker.agreeing_frame_count)
    ]

    assert set(outcomes) == {SightingOutcome.TURNED_DOWN}
    np.testing.assert_allclose(
        tracker.tracks[GarmentKeypoint.WAIST_LEFT].position,
        hem()[GarmentKeypoint.WAIST_LEFT],
    )


def test_a_keypoint_not_seen_for_long_may_lie_anywhere(
    tracker: KeypointTracker,
) -> None:
    """
    After the T-shirt was out of view for long, it is found wherever it lies now.
    """
    outcomes = tracker.update(
        positions=hem(shift=0.6), time=tracker.forgetting_time + 1.0
    )

    assert outcomes[GarmentKeypoint.WAIST_LEFT] is SightingOutcome.STARTED
    np.testing.assert_allclose(
        tracker.tracks[GarmentKeypoint.WAIST_LEFT].position,
        hem(shift=0.6)[GarmentKeypoint.WAIST_LEFT],
    )


def test_another_garment_may_have_a_hem_of_another_length(
    tracker: KeypointTracker,
) -> None:
    """
    The next T-shirt laid out is followed like the first one.
    """
    start = tracker.forgetting_time + 1.0
    tracker.update(positions=hem(length=0.6), time=start)

    outcomes = tracker.update(positions=hem(length=0.6, shift=0.02), time=start + 0.25)

    assert set(outcomes.values()) == {SightingOutcome.FOLLOWED}
