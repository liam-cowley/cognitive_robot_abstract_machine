"""
Follows keypoints lying on a surface from frame to frame, so that one hidden or mistaken in
a frame keeps its place.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np
from typing_extensions import TYPE_CHECKING

from robokudo.types.tshirt_keypoints import GarmentKeypoint

if TYPE_CHECKING:
    import numpy.typing as npt

# %% what is known of one keypoint


class SightingOutcome(Enum):
    """
    What a new position of a keypoint did to the one kept.
    """

    STARTED = auto()
    """
    The keypoint was not known, or not seen for too long, and is taken to lie there.
    """

    FOLLOWED = auto()
    """
    The kept position moved towards the new one.
    """

    MOVED = auto()
    """
    Enough frames agreed on another place, where the keypoint is taken to lie now.
    """

    TURNED_DOWN = auto()
    """
    The new position is not believed, and the old one stays.
    """


@dataclass(kw_only=True, eq=False)
class KeypointTrack:
    """
    Where a keypoint lies as far as the frames so far tell.
    """

    position: npt.NDArray[np.float64]
    """
    The (x, y, z) the keypoint is taken to lie at, in the world.
    """

    seen_at: float
    """
    When a frame last confirmed it, in seconds.
    """

    contradictions: list[npt.NDArray[np.float64]] = field(default_factory=list)
    """
    The positions turned down since then that lie close together.
    """


# %% tracker


@dataclass(kw_only=True, eq=False)
class KeypointTracker:
    """
    Keeps the positions of keypoints, and moves them only as far as cloth moves or as
    several frames agree.
    """

    tolerance: float = 0.025
    """
    How far from its kept position a keypoint is believed at once, in metres.
    """

    drift_velocity: float = 0.03
    """
    By how much that distance grows while the keypoint is not seen, in metres per second.
    """

    largest_tolerance: float = 0.08
    """
    How large that distance grows at most, in metres.
    """

    following_share: float = 0.5
    """
    Which part of the way to a believed position the kept one moves.
    """

    agreeing_frame_count: int = 4
    """
    How many frames in a row have to agree on another place before it is believed.
    """

    agreement_radius: float = 0.012
    """
    How close to each other positions agree, in metres.
    """

    largest_move: float = 0.12
    """
    From how far away a position is never believed, in metres.
    """

    forgetting_time: float = 5.0
    """
    After how long without being seen a keypoint may lie anywhere, in seconds.
    """

    flat_pairs: tuple[tuple[GarmentKeypoint, GarmentKeypoint], ...] = (
        (GarmentKeypoint.WAIST_LEFT, GarmentKeypoint.WAIST_RIGHT),
        (GarmentKeypoint.NECK_LEFT, GarmentKeypoint.NECK_RIGHT),
    )
    """
    Keypoints joined by a straight piece of cloth lying flat, which stay as far apart as
    they were first seen.
    """

    distance_tolerance: float = 0.03
    """
    By how much the distance within such a pair may differ from the first, in metres.
    """

    tracks: dict[GarmentKeypoint, KeypointTrack] = field(
        init=False, default_factory=dict
    )
    """
    What is known of each keypoint seen so far.
    """

    _pair_distances: dict[tuple[GarmentKeypoint, GarmentKeypoint], float] = field(
        init=False, default_factory=dict, repr=False
    )
    """
    How far apart the keypoints of each pair were first seen, in metres.
    """

    def update(
        self,
        *,
        positions: dict[GarmentKeypoint, npt.NDArray[np.float64]],
        time: float,
    ) -> dict[GarmentKeypoint, SightingOutcome]:
        """
        :param positions: Where a frame shows keypoints, as (x, y, z) in the world, leaving
            out those something hides.
        :param time: When the frame was taken, in seconds.
        :return: What became of each of these positions.
        """
        previous = {
            keypoint: track.position.copy() for keypoint, track in self.tracks.items()
        }
        outcomes = {
            keypoint: self._see(
                keypoint=keypoint, position=position, time=time, positions=positions
            )
            for keypoint, position in positions.items()
        }
        self._take_partners_along(outcomes=outcomes, previous=previous)
        for pair in self.flat_pairs:
            if pair not in self._pair_distances and all(
                keypoint in self.tracks for keypoint in pair
            ):
                self._pair_distances[pair] = float(
                    np.linalg.norm(
                        self.tracks[pair[0]].position - self.tracks[pair[1]].position
                    )
                )
        return outcomes

    def _see(
        self,
        *,
        keypoint: GarmentKeypoint,
        position: npt.NDArray[np.float64],
        time: float,
        positions: dict[GarmentKeypoint, npt.NDArray[np.float64]],
    ) -> SightingOutcome:
        """
        :param keypoint: A keypoint.
        :param position: Where the frame shows it.
        :param time: When the frame was taken, in seconds.
        :param positions: Where the frame shows all its keypoints.
        :return: What became of the position.
        """
        track = self.tracks.get(keypoint)
        if track is None or time - track.seen_at > self.forgetting_time:
            self.tracks[keypoint] = KeypointTrack(position=position, seen_at=time)
            # it may be another garment now, whose hem is as long as it is seen next
            self._pair_distances = {
                pair: distance
                for pair, distance in self._pair_distances.items()
                if keypoint not in pair
            }
            return SightingOutcome.STARTED
        distance = np.linalg.norm(position - track.position)
        if distance > self.largest_move or not self._keeps_pair_distances(
            keypoint=keypoint, position=position, positions=positions
        ):
            return SightingOutcome.TURNED_DOWN
        tolerance = min(
            self.largest_tolerance,
            self.tolerance + self.drift_velocity * max(time - track.seen_at, 0.0),
        )
        if distance <= tolerance:
            track.position = track.position + self.following_share * (
                position - track.position
            )
            track.seen_at = time
            track.contradictions = []
            return SightingOutcome.FOLLOWED
        track.contradictions = [
            other
            for other in track.contradictions
            if np.linalg.norm(other - position) < self.agreement_radius
        ] + [position]
        if len(track.contradictions) < self.agreeing_frame_count:
            return SightingOutcome.TURNED_DOWN
        self.tracks[keypoint] = KeypointTrack(
            position=np.mean(track.contradictions, axis=0), seen_at=time
        )
        return SightingOutcome.MOVED

    def _keeps_pair_distances(
        self,
        *,
        keypoint: GarmentKeypoint,
        position: npt.NDArray[np.float64],
        positions: dict[GarmentKeypoint, npt.NDArray[np.float64]],
    ) -> bool:
        """
        :param keypoint: A keypoint.
        :param position: Where the frame shows it.
        :param positions: Where the frame shows all its keypoints.
        :return: Whether it is as far from its partner as first seen, wherever the frame
            or the frames before show the partner.
        """
        for pair, distance in self._pair_distances.items():
            if keypoint not in pair:
                continue
            partner = pair[0] if keypoint is pair[1] else pair[1]
            partner_positions = [self.tracks[partner].position]
            if partner in positions:
                partner_positions.append(positions[partner])
            if not any(
                abs(np.linalg.norm(position - other) - distance)
                < self.distance_tolerance
                for other in partner_positions
            ):
                return False
        return True

    def _take_partners_along(
        self,
        *,
        outcomes: dict[GarmentKeypoint, SightingOutcome],
        previous: dict[GarmentKeypoint, npt.NDArray[np.float64]],
    ) -> None:
        """
        Move each keypoint that was not seen along with its partner that was.

        :param outcomes: What became of the positions in the frame.
        :param previous: Where the keypoints were before the frame.
        """
        believed = {
            keypoint
            for keypoint, outcome in outcomes.items()
            if outcome in (SightingOutcome.FOLLOWED, SightingOutcome.MOVED)
        }
        for pair in self._pair_distances:
            for seen, unseen in (pair, pair[::-1]):
                if seen in believed and unseen not in believed:
                    track = self.tracks[unseen]
                    track.position = track.position + (
                        self.tracks[seen].position - previous[seen]
                    )
