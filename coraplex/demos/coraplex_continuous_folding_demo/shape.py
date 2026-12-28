"""
Finds the points of a partly folded T-shirt from the lengths the robot measured when it
lay flat.
"""

import os
import numpy as np

UP_THE_SLEEVE = float(
    os.environ.get("SLEEVE", 0.7)
)  # how far from the lower to the upper corner of the sleeve opening the hand pinches
INWARD = 0.45  # the shoulder point to pinch lies this far from the shoulder keypoint to the collar's


def sleeve_corners(points, corners, outline, flat, hem):
    """
    The two corners of the opening of the sleeve that sticks out farthest from the hem:
    keypoints of any name or outline corners, as far apart as on the flat shirt and
    joined by an edge of the cloth.

    The names say nothing here, as RoboKudo takes the sleeve of a folded shirt for a
    left, a right one or a hem.
    """
    c = [
        (np.array(v[:2]), float(v[3]))
        for k, v in points.items()
        if v[3] >= 0.15 and not k.startswith("neck")
    ] + [(np.array(p), 0.0) for p in corners]
    best = None
    for i, (p, cp) in enumerate(c):
        for q, cq in c[i + 1 :]:
            off = abs(np.linalg.norm(p - q) - flat["opening"])
            if off > 0.05:
                continue
            along = max(
                np.linalg.norm(outline - (p + (q - p) * k), axis=1).min()
                for k in (0, 0.25, 0.5, 0.75, 1)
            )
            if along > 0.04:
                continue
            cost = (
                2 * off
                + 3 * along
                - np.linalg.norm((p + q) / 2 - hem)
                - 0.1 * (cp + cq)
            )
            if best is None or cost < best[0]:
                best = (cost, p, q)
    return best and best[1:]


def measure_flat(points, side):
    """
    Lengths of one side of the flat shirt between its keypoints; mirrored where that
    sleeve was missed.
    """
    o = {"left": "right", "right": "left"}[side]
    for s in (side, o):
        k = [
            points.get(f"{n}")
            for n in (
                f"sleeve_{s}_top",
                f"sleeve_{s}_bottom",
                f"shoulder_{s}",
                f"neck_{s}",
            )
        ]
        if all(q is not None and q[3] > 0.4 for q in k):
            t, b, h, n = [np.array(q[:2]) for q in k]
            h = h + (n - h) * INWARD
            return dict(
                opening=np.linalg.norm(t - b),
                top=np.linalg.norm(t - h),
                bottom=np.linalg.norm(b - h),
            )


def shoulder(points, corners, outline, flat, hem):
    """
    Where two distances from the sleeve opening meet, on the edge of the cloth nearest
    to it.
    """
    s = sleeve_corners(points, corners, outline, flat, hem)
    if s is None:
        return None
    t, b = sorted(s, key=lambda q: -np.linalg.norm(q - hem))
    u = b - t
    d = np.linalg.norm(u)
    u /= d
    a = (flat["top"] ** 2 - flat["bottom"] ** 2 + d * d) / (2 * d)
    h = np.sqrt(max(flat["top"] ** 2 - a * a, 0))
    n = np.array([-u[1], u[0]])
    centre = outline.mean(0)
    p = min(
        (t + a * u + k * h * n for k in (1, -1)),
        key=lambda q: (
            np.linalg.norm(outline - q, axis=1).min() + 0.2 * np.linalg.norm(q - centre)
        ),
    )
    q = outline[np.argmin(np.linalg.norm(outline - p, axis=1))]
    return q + (centre - q) / np.linalg.norm(centre - q) * 0.015, float(
        np.linalg.norm(q - p)
    )


def hem_corners(points, corners, width, left, right, outline):
    """
    The pair of hem keypoints or outline corners as far apart as the hem is long,
    nearest to where the corners were.
    """
    c = [
        (np.array(v[:2]), float(v[3]), k)
        for k, v in points.items()
        if k.startswith(("waist", "hem_")) and v[3] >= 0.25
    ] + [(np.array(p), 0.0, "outline") for p in corners]
    best = None
    for i, (p, cp, kp) in enumerate(c):
        for j, (q, cq, kq) in enumerate(c):
            if i == j:
                continue
            off = abs(np.linalg.norm(p - q) - width)
            if off > 0.15 * width:
                continue
            along = max(
                np.linalg.norm(outline - (p + (q - p) * k), axis=1).min()
                for k in (0.25, 0.5, 0.75)
            )  # the hem is an edge of the cloth
            cost = (
                4 * max(along - 0.02, 0)
                + np.linalg.norm(p - left)
                + np.linalg.norm(q - right)
                + 2 * off
                - 0.15 * (cp + cq)
            )
            if best is None or cost < best[0]:
                best = (cost, p, q, kp, kq)
    return best and best[1:]


def sleeve_opening(points, corners, outline, flat, hem):
    """
    A point of the sleeve opening, seen from its corner nearer to the hem: far from the
    shoulder already laid down, so it can be carried over without pulling the shirt.
    """
    s = sleeve_corners(points, corners, outline, flat, hem)
    if s is None:
        return None
    b = min(s, key=lambda q: np.linalg.norm(q - hem))
    o = max(s, key=lambda q: np.linalg.norm(q - hem))
    centre = outline.mean(0)
    p = b + (o - b) * UP_THE_SLEEVE
    return p + (centre - p) / np.linalg.norm(centre - p) * 0.015, 0.0
