"""
Makes coarser shirts of even triangles from the one of 50,000 points: the cells around
evenly spread points, joined where three cells meet.

coarser_shirts.py DIRECTORY 2000 4000 ...
"""

from pathlib import Path
import numpy as np, trimesh, sys
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

DIRECTORY = Path(sys.argv[1])
m = trimesh.load(DIRECTORY / "shirt_50000.obj", process=False)
for n in map(int, sys.argv[2:]):
    f = m
    while len(f.vertices) < 14 * n:
        f = f.subdivide()
    v, F = np.asarray(f.vertices), np.asarray(f.faces)
    E = f.edges_unique
    L = f.edges_unique_length
    N = len(v)
    G = csr_matrix(
        (np.r_[L, L], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (N, N)
    )
    b = f.edges_sorted
    u, c = np.unique(b, axis=0, return_counts=True)
    B = u[c == 1]
    onb = np.unique(B)
    h = np.sqrt(f.area / n * 2 / np.sqrt(3))
    # evenly along the open seams
    BG = csr_matrix(
        (
            np.r_[[1e-9 + np.linalg.norm(v[B[:, 0]] - v[B[:, 1]], axis=1)] * 2].ravel(),
            (np.r_[B[:, 0], B[:, 1]], np.r_[B[:, 1], B[:, 0]]),
        ),
        (N, N),
    )
    from scipy.sparse.csgraph import connected_components

    k, lab = connected_components(BG)
    fixed = []
    for l in np.unique(lab[onb]):
        loop = [np.flatnonzero(lab == l)[0]]
        prev = -1
        while True:
            nb = [x for x in BG[loop[-1]].indices if x != prev]
            prev = loop[-1]
            if not nb or nb[0] == loop[0] and len(loop) > 2:
                break
            loop.append(nb[0])
            if len(loop) > N:
                raise SystemExit("loop")
        p = v[loop + [loop[0]]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        q = max(3, round(s[-1] / h))
        fixed += [
            loop[i]
            for i in np.unique(
                np.searchsorted(s, np.arange(q) * s[-1] / q).clip(0, len(loop) - 1)
            )
        ]
    fixed = np.array(fixed)
    rng = np.random.default_rng(0)
    area = np.bincount(F.ravel(), np.repeat(f.area_faces / 3, 3), N)
    free = np.setdiff1d(np.arange(N), onb)
    w = area[free]
    seeds = np.r_[fixed, rng.choice(free, n - len(fixed), replace=False, p=w / w.sum())]
    for it in range(40):
        d, _, src = dijkstra(G, indices=seeds, min_only=True, return_predecessors=True)
        idx = np.full(N, -1)
        idx[seeds] = np.arange(len(seeds))
        lab = idx[src]
        a = area
        cen = (
            np.stack([np.bincount(lab, a * v[:, i], len(seeds)) for i in range(3)], 1)
            / np.bincount(lab, a, len(seeds))[:, None]
        )
        q = np.linalg.norm(v - cen[lab], axis=1)
        q[onb] += 1
        o = np.lexsort((q, lab))
        first = o[np.r_[True, np.diff(lab[o]) > 0]]
        new = first.copy()
        new[: len(fixed)] = fixed
        seeds = new
    d, _, src = dijkstra(G, indices=seeds, min_only=True, return_predecessors=True)
    idx[:] = -1
    idx[seeds] = np.arange(len(seeds))
    lab = idx[src]
    T = lab[F]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    _, i = np.unique(np.sort(T, 1), axis=0, return_index=True)
    t = trimesh.Trimesh(v[seeds], T[i], process=False)
    t.export(DIRECTORY / f"shirt_{n}.obj")
    c = np.bincount(t.edges_unique_inverse)
    print(
        n,
        len(t.vertices),
        len(t.faces),
        "edge mm",
        (1000 * np.percentile(t.edges_unique_length, [1, 50, 99])).round(1),
        "extent",
        t.extents.round(3),
        "area %.3f of %.3f" % (t.area, m.area),
        "edges with >2",
        (c > 2).sum(),
        "open seams",
        len(t.outline().entities),
        "unused",
        len(t.vertices) - len(np.unique(T)),
        "comp",
        len(t.split(only_watertight=False)),
        flush=True,
    )
