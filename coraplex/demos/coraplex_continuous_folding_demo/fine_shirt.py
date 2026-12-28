"""
Makes the T-shirt of 50,000 points: RGBench's green_tshirt_40k.obj (CC BY 4.0) at the
size of an adult's, its longest edges halved.

fine_shirt.py green_tshirt_40k.obj DIRECTORY
"""

import sys
from pathlib import Path
import numpy as np, trimesh, networkx as nx
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

SX, SY = 0.92, 0.87
WANT = 50000
m = trimesh.load(sys.argv[1], process=False)
m.merge_vertices(merge_tex=True, merge_norm=True)
m.update_faces(m.nondegenerate_faces())
r = np.asarray(m.vertices) * [SX, SY, 1.0]
r[:, 2] -= r[:, 2].min()
G = np.asarray(m.faces)
while len(r) < WANT:
    t = trimesh.Trimesh(r, G, process=False)
    E, EF = np.asarray(t.face_adjacency_edges), np.asarray(t.face_adjacency)
    L = np.linalg.norm(r[E[:, 0]] - r[E[:, 1]], axis=1)
    used = np.zeros(len(G), bool)
    mid = []
    new = []
    floor = np.percentile(L, 60)
    for e in np.argsort(-L):
        if len(r) + len(mid) == WANT or L[e] < floor:
            break
        f, g = EF[e]
        if used[f] or used[g]:
            continue
        used[f] = used[g] = True
        a, b = E[e]
        x = len(r) + len(mid)
        mid.append((a, b))
        for q in (f, g):
            c = G[q]
            new += [[x if v == b else v for v in c], [x if v == a else v for v in c]]
    r = np.vstack([r, r[np.array(mid)].mean(1)])
    G = np.vstack([G[~used], np.array(new)])
    print("now", len(r), len(G))
m = trimesh.Trimesh(r, G, process=False)
F = np.asarray(m.faces)
E = np.asarray(m.edges_unique)
print(
    "edges cm",
    (100 * np.percentile(m.edges_unique_length, [0, 5, 50, 95, 100])).round(2),
    "winding",
    m.is_winding_consistent,
    "area",
    round(m.area, 3),
    "extents",
    m.extents.round(3),
    "comp",
    len(m.split(only_watertight=False)),
)


def crossings(v):
    c = v[F].mean(1)
    mid = v[E].mean(1)
    R = (
        np.linalg.norm(v[F] - c[:, None], axis=2).max()
        + np.linalg.norm(v[E[:, 0]] - v[E[:, 1]], axis=1).max() / 2
    )
    pairs = cKDTree(mid).query_ball_tree(cKDTree(c), R)
    e = np.repeat(np.arange(len(E)), [len(p) for p in pairs])
    f = np.concatenate([np.array(p, int) for p in pairs])
    ok = ~(F[f][:, :, None] == E[e][:, None, :]).any((1, 2))
    e, f = e[ok], f[ok]
    a, b = v[E[e, 0]], v[E[e, 1]]
    t = v[F[f]]
    d = b - a
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    h = np.cross(d, e2)
    det = (e1 * h).sum(1)
    det = np.where(np.abs(det) < 1e-14, np.nan, det)
    s_ = a - t[:, 0]
    u = (s_ * h).sum(1) / det
    q = np.cross(s_, e1)
    w = (d * q).sum(1) / det
    k = (e2 * q).sum(1) / det
    hit = (u >= 0) & (w >= 0) & (u + w <= 1) & (k >= 0) & (k <= 1)
    return e[hit], f[hit]


e, f = crossings(r)
print("crossings as made", len(e))
print(r[E[e]].mean(1)[:: max(1, len(e) // 15)].round(3))
n = m.face_normals
up = n[:, 2] > 0
adj = m.face_adjacency
g = nx.Graph()
g.add_nodes_from(range(len(F)))
g.add_edges_from(adj[up[adj[:, 0]] == up[adj[:, 1]]].tolist())
print(
    "patches", sorted((len(c) for c in nx.connected_components(g)), reverse=True)[:12]
)
m.export(Path(sys.argv[2]) / "shirt_50000.obj")
