"""
Where the keypoints of the T-shirt lie, kept from picture to picture.

A new position counts only where the camera really sees the cloth and only as far from
the expected one as the cloth can have moved since; otherwise the old one stays. Several
pictures that agree on another place win in the end.
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass(kw_only=True)
class Track:
    """
    One keypoint.
    """

    position: np.ndarray
    seen_at: float
    others: list = field(
        default_factory=list
    )  # what was turned down since it was last seen


@dataclass(kw_only=True)
class KeypointTracker:
    """
    The keypoints, each with its own memory.
    """

    allowed: float = 0.025  # m a keypoint may be off its place at once
    speed: float = 0.03  # m/s by which that grows while it is not seen
    at_most: float = 0.08  # m
    trust: float = 0.5  # how far the kept position goes towards a new one
    agreeing: int = (
        4  # results that agree on another place, one after the other, before it counts
    )
    together: tuple = ()  # groups of keypoints on the same straight, flat piece of cloth: one that is not seen moves along with those that are
    stretch: float = 0.03  # m by which the distances within such a group may differ from those at the start
    distances: dict = field(default_factory=dict)
    farthest: float = 0.12  # m a keypoint may turn out to have moved; farther is a mistake, or needs the robot to look for the T-shirt afresh
    tracks: dict = field(default_factory=dict)
    counts: dict = field(
        default_factory=lambda: dict(taken=0, kept=0, moved=0, hidden=0)
    )

    def start(s, points, t):
        s.tracks = {
            k: Track(position=np.array(p[:2], float), seen_at=t)
            for k, p in points.items()
        }
        s.distances = {
            (a, b): float(np.linalg.norm(s.tracks[a].position - s.tracks[b].position))
            for g in s.together
            for a in g
            for b in g
            if a != b and a in s.tracks and b in s.tracks
        }

    def _fits(s, k, p, points):
        """:return: whether a keypoint at `p` is still as far from the others of its group, where they were seen in this picture or last"""
        for g in s.together:
            if k in g:
                for o in g:
                    if (k, o) in s.distances and not any(
                        abs(np.linalg.norm(p - np.asarray(q)[:2]) - s.distances[k, o])
                        < s.stretch
                        for q in ([points[o]] if o in points else [])
                        + [s.tracks[o].position]
                    ):
                        return False
        return True

    @property
    def points(s):
        return {k: q.position.copy() for k, q in s.tracks.items()}

    def update(s, points, t, visible=lambda p: True):
        """:param visible: tells whether nothing hides a place on the table. :return: what happened to each keypoint"""
        r = {}
        before = s.points
        for k, p in (points or {}).items():
            if k not in s.tracks:
                continue
            q = s.tracks[k]
            p = np.array(p[:2], float)
            if not visible(p):
                r[k] = "hidden"
                s.counts["hidden"] += 1
                continue
            if not s._fits(k, p, points):
                r[k] = "kept"
                s.counts["kept"] += 1
                continue
            limit = min(s.at_most, s.allowed + s.speed * max(t - q.seen_at, 0))
            if np.linalg.norm(p - q.position) <= limit:
                q.position = q.position + s.trust * (p - q.position)
                q.seen_at = t
                q.others = []
                r[k] = "taken"
                s.counts["taken"] += 1
                continue
            if np.linalg.norm(p - q.position) > s.farthest:
                r[k] = "kept"
                s.counts["kept"] += 1
                continue
            q.others = [x for x in q.others if np.linalg.norm(x - p) < 0.012][
                -s.agreeing :
            ] + [p]
            if len(q.others) >= s.agreeing:
                q.position = np.mean(q.others, axis=0)
                q.seen_at = t
                q.others = []
                r[k] = "moved"
                s.counts["moved"] += 1
            else:
                r[k] = "kept"
                s.counts["kept"] += 1
        for group in s.together:
            on = [k for k in group if r.get(k) in ("taken", "moved")]
            if on:
                shift = np.mean([s.tracks[k].position - before[k] for k in on], axis=0)
                for k in group:
                    if k in s.tracks and k not in on:
                        s.tracks[k].position = s.tracks[k].position + shift
        return r
