"""
Follows a T-shirt that slides over the table: the rigid motion of the cloth since the
look the landmarks came from, from keypoints and outline that are still visible.
"""

import numpy as np
from scipy.spatial import cKDTree


def rigid(a, b, w):
    """:return: rotation and shift that bring the points `a` onto `b` best, weighted"""
    w = w / w.sum()
    ma, mb = w @ a, w @ b
    u, _, v = np.linalg.svd((a - ma).T @ ((b - mb) * w[:, None]))
    d = np.sign(np.linalg.det(v.T @ u.T))
    r = v.T @ np.diag([1, d]) @ u.T
    return r, mb - r @ ma


class Follower:
    def __init__(s, looked, keep=lambda name, p: True):
        """:param looked: what RoboKudo saw when the landmarks were taken"""
        s.names = [
            k
            for k, v in looked["keypoints"].items()
            if v[3] >= 0.3 and keep(k, np.array(v[:2]))
        ]
        s.reference = {k: np.array(looked["keypoints"][k][:2]) for k in s.names}
        s.confidence = {k: looked["keypoints"][k][3] for k in s.names}
        s.outline = looked["edges"].outline[:, :2]
        s.r, s.t = np.eye(2), np.zeros(2)
        s.history = []

    def update(s, o, limit=0.02):
        """:return: whether the picture showed enough to tell where the cloth is, then in :attr:`r` and :attr:`t`"""
        k = o["keypoints"]
        n = [q for q in s.names if q in k and k[q][3] >= 0.5]
        how = None
        if len(n) >= 3:
            a = np.array([s.reference[q] for q in n])
            b = np.array([k[q][:2] for q in n])
            w0 = np.array([k[q][3] for q in n])
            best = None
            for i in range(len(n)):  # the pair of points most others agree with
                for j in range(i + 1, len(n)):
                    if np.linalg.norm(a[i] - a[j]) < 0.08:
                        continue
                    r, t = rigid(a[[i, j]], b[[i, j]], np.ones(2))
                    e = np.linalg.norm(a @ r.T + t - b, axis=1)
                    c = (w0 * (e < limit)).sum()
                    if best is None or c > best[0]:
                        best = (c, e < limit)
            if best and best[1].sum() >= 3:
                g = best[1]
                r, t = rigid(a[g], b[g], w0[g])
                how = (
                    "keypoints",
                    int(g.sum()),
                    float(np.linalg.norm(a[g] @ r.T + t - b[g], axis=1).mean()),
                )
        if how is None and o.get("edges") is not None:
            # the seen outline laid onto the earlier one, leaving out what the arm covers
            q = o["edges"].outline[:, :2]
            q = q[:: max(1, len(q) // 400)]
            r, t = s.r.copy(), s.t.copy()
            for _ in range(40):
                d, i = cKDTree(s.outline @ r.T + t).query(q)
                g = d <= max(np.quantile(d, 0.6), 0.004)
                g &= d < 0.06
                if g.sum() < 40:
                    return False
                r, t = rigid(s.outline[i[g]], q[g], np.ones(g.sum()))
            d, _ = cKDTree(s.outline @ r.T + t).query(q)
            near = (d < 0.006).mean()
            if near < 0.5:
                return False
            how = ("outline", round(float(near), 2), float(np.median(d)))
        if how is None:
            return False
        s.r, s.t, s.how = r, t, how
        return True

    def moved(s, p):
        return np.asarray(p)[:2] @ s.r.T + s.t

    def shift(s, p):
        return float(np.linalg.norm(s.moved(p) - np.asarray(p)[:2]))


def in_view(points, o, focal=320 / np.tan(1.01229 / 2), slack=0.05):
    """:return: which points of the table the camera sees, with nothing such as the arm in front of them"""
    X = o["world_T_camera"]
    c = (points - X[:3, 3]) @ X[:3, :3]
    h, w = o["depth"].shape[:2]
    u = np.rint(c[:, :2] / c[:, 2:] * focal + [w / 2, h / 2]).astype(int)
    ok = (c[:, 2] > 0) & (u >= 0).all(1) & (u[:, 0] < w) & (u[:, 1] < h)
    r = np.zeros(len(points), bool)
    r[ok] = o["depth"].reshape(h, w)[u[ok, 1], u[ok, 0]] > c[ok, 2] - slack
    return r


def offset_of_line(
    points,
    start,
    direction,
    normal,
    length,
    visible,
    reach=0.06,
    window=0.006,
    enough=0.04,
):
    """
    How far a straight edge of the cloth has moved sideways, along `normal`, which
    points into the cloth.

    The outermost straight piece of the outline is the cloth's own edge, as the arm only
    ever hides cloth; and only where the camera sees the place the edge was at does a
    missing edge mean that the cloth is gone from there
    """
    along = np.arange(0.01, length - 0.01, 0.005)
    seen = visible(start + along[:, None] * direction)
    if seen.sum() * 0.005 < enough:
        return None
    q = points - start
    t, d = q @ direction, q @ normal
    k = (t > 0.01) & (t < length - 0.01) & (abs(d) < reach)
    k[k] &= seen[np.clip(((t[k] - 0.01) / 0.005).astype(int), 0, len(along) - 1)]
    d = np.sort(d[k])
    if len(d) < 8:
        return None
    spacing = np.median(np.linalg.norm(np.diff(points, axis=0), axis=1))
    n = np.searchsorted(d, d + window) - np.arange(len(d))
    i = np.flatnonzero(n * max(spacing, 5e-4) > enough)
    return float(np.median(d[i[0] : i[0] + n[i[0]]])) if len(i) else None


def corner_moved(o, left, right, top, depth=0.22):
    """:return: how far the packet's hem has moved, or None if too little of its edges is visible"""
    outline = o["edges"].outline[:, :2]
    visible = lambda p: in_view(np.c_[p, np.full(len(p), top)], o)
    along = (right - left) / np.linalg.norm(right - left)
    inward = np.array([-along[1], along[0]])
    inward *= np.sign(inward[0])
    a = offset_of_line(outline, left, inward, along, depth, visible)
    b = offset_of_line(
        outline, left, along, inward, np.linalg.norm(right - left), visible
    )
    return None if a is None and b is None else along * (a or 0.0) + inward * (
        b or 0.0
    ), (a, b)
