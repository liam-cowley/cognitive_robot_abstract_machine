"""
film_twin.py RUN OUT.mp4 [still=1,2,3]: the run, its twin, the camera's picture, the
filled one, and both shirts from above.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import sys, pickle, numpy as np, mujoco, cv2, imageio.v2 as imageio

run, out = sys.argv[1:3]
still = next(
    (list(map(float, x[6:].split(","))) for x in sys.argv if x.startswith("still=")),
    None,
)
O = mujoco.mjtObj
F = 320 / np.tan(1.01229 / 2)


def text(a, t, p, s=0.7, k=2, c=(255, 255, 255)):
    for q, w in (((0, 0, 0), k + 3), (c, k)):
        cv2.putText(a, t, p, 0, s, q, w, cv2.LINE_AA)


a, _ = pickle.load(open(run + "/moments.pkl", "rb"))
C = np.memmap(run + "/cloth.i16", np.int16, mode="r").reshape(-1, 50000, 3)
T = np.array([x[0] for x in a])
w = pickle.load(open(run + "_twin/twin.pkl", "rb"))
K = w["kept"]
TK = np.array([x[0] for x in K])
trace = pickle.load(open(run + "/trace.pkl", "rb"))
TT = np.array([x["t"] for x in trace])


def cam(look, dist, az, el):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = look
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


class Scene:
    def __init__(s, f, color=None):
        m = s.m = mujoco.MjModel.from_binary_path(f)
        s.d = mujoco.MjData(m)
        N = lambda b: mujoco.mj_id2name(m, O.mjOBJ_BODY, b) or ""
        m.vis.global_.offwidth, m.vis.global_.offheight = 960, 520
        m.vis.quality.shadowsize = 8192
        m.vis.quality.offsamples = 8
        m.vis.headlight.ambient[:] = 0.24
        m.vis.headlight.diffuse[:] = 0.28
        m.vis.headlight.specular[:] = 0.05
        m.light_cutoff[:] = 55
        m.light_exponent[:] = 0.5
        m.stat.extent = 2.0
        m.vis.map.znear = 0.02
        body = [N(b) for b in range(m.nbody)]
        root = next(b for b, n in enumerate(body) if n.endswith("base_footprint"))
        mine = np.zeros(m.nbody, bool)
        mine[root] = True
        for b in range(root + 1, m.nbody):
            mine[b] = mine[m.body_parentid[b]]
        for g in range(m.ngeom):
            if N(m.geom_bodyid[g]).startswith("desk"):
                m.geom_rgba[g] = [0.72, 0.53, 0.36, 1]
                m.geom_matid[g] = -1
        if color is not None:
            m.flex_rgba[:] = color
            m.geom_group[mine[m.geom_bodyid] & (m.geom_group == 5)] = 2
        s.mine = np.flatnonzero(mine[m.geom_bodyid])
        s.group = m.geom_group[s.mine].copy()
        s.r = mujoco.Renderer(m, 520, 960)
        s.t = mujoco.Renderer(m, 480, 640)

    def show(s, q, p):
        s.d.qpos[:] = q
        s.m.flex_vert[:] = p
        mujoco.mj_forward(s.m, s.d)
        s.d.flexvert_xpos[:] = p

    def draw(s, c):
        s.r.update_scene(s.d, c)
        return s.r.render().copy()

    def above(s, c):
        s.m.geom_group[s.mine] = 5
        s.t.update_scene(s.d, c)
        f = s.t.render().copy()
        s.m.geom_group[s.mine] = s.group
        return f


real, tw = (
    Scene(run + "/scene.mjb"),
    Scene(run + "_twin/twin.mjb", [0.93, 0.55, 0.16, 1]),
)
main = cam((-0.10, 0.62, 0.80), 1.55, 130, -34)
HEM = ("LEFT_HEM", "RIGHT_HEM")
lerp = lambda ts, t: (lambda j, u: (j, u))(
    int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)), 0
)


def project(X, p):
    c = X[:3, :3].T @ (np.asarray(p) - X[:3, 3])
    return (
        None if c[2] < 0.1 else (int(c[0] / c[2] * F + 320), int(c[1] / c[2] * F + 240))
    )


def panel(x, key, points, color):
    f = cv2.imdecode(x[key], 1)[..., ::-1].copy()
    if key == "filled":
        k, _ = cv2.findContours(
            cv2.imdecode(x["mask"], 0), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        cv2.drawContours(f, k, -1, (255, 150, 40), 2, cv2.LINE_AA)
    for n in HEM:
        u = project(x["X"], x["truth"][n])
        u and cv2.circle(f, u, 13, (255, 255, 255), 2, cv2.LINE_AA)
    for n in ("waist_left", "waist_right"):
        if n in x[points]:
            u = project(x["X"], x[points][n][:3])
            u and (
                cv2.circle(f, u, 8, (0, 0, 0), -1, cv2.LINE_AA),
                cv2.circle(f, u, 6, color, -1, cv2.LINE_AA),
            )
    return f


def frame(t):
    i = int(np.clip(np.searchsorted(T, t), 1, len(T) - 1))
    u = np.clip((t - T[i - 1]) / (T[i] - T[i - 1]), 0, 1)
    P = lambda i: C[i] / 32000.0 + [0.23, 0.33, 0.8]
    q = (1 - u) * a[i - 1][1] + u * a[i][1]
    p = (1 - u) * P(i - 1) + u * P(i)
    real.show(q, p)
    f = np.zeros((1080, 1920, 3), np.uint8)
    f[40:560, :960] = real.draw(main)
    c = cam(
        (
            p[:, 0].min() / 2 + min(p[:, 0].max(), 0.05) / 2,
            (p[:, 1].min() + p[:, 1].max()) / 2,
            0.76,
        ),
        0.95,
        180,
        -89,
    )
    up = real.above(c)
    l = a[i][2]
    l = l[0] if isinstance(l, tuple) else l
    if t >= TK[0]:
        j = int(np.clip(np.searchsorted(TK, t), 1, len(TK) - 1))
        v = np.clip((t - TK[j - 1]) / max(TK[j] - TK[j - 1], 1e-6), 0, 1)
        z = (1 - v) * K[j - 1][1] + v * K[j][1]
        tw.show(q, z)
        f[40:560, 960:] = tw.draw(main)
        s = 240 / np.tan(math_fov / 2) / (c.distance)
        b = tw.above(c)
        g = b.astype(int)
        m = ((g[..., 0] > g[..., 2] * 2) & (g[..., 0] - g[..., 2] > 60)).astype(
            np.uint8
        )
        base = above_empty(c)
        d_ = np.abs(g - base.astype(int)).sum(2) > 40
        m = cv2.morphologyEx(
            (d_).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
        )
        k, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(
            up, [x for x in k if len(x) > 150], -1, (255, 150, 40), 2, cv2.LINE_AA
        )
    else:
        text(f, "starts as soon as RoboKudo knows where the hem lies", (1130, 300), 0.8)
    f[600:1080, 1280:] = up
    k = int(np.searchsorted(TT, t, side="right")) - 1
    if k >= 0:
        x = trace[k]
        f[600:1080, :640] = panel(x, "rgb", "raw", (255, 60, 60))
        f[600:1080, 640:1280] = panel(x, "filled", "twin", (60, 230, 90))
    text(
        f, '"real" T-shirt, 50,000 points     t = %4.1f s   %s' % (t, l), (12, 28), 0.72
    )
    text(
        f,
        "twin, 2,000 points: only gets joints, grip and visible edges",
        (972, 28),
        0.72,
    )
    text(f, "camera (red: hem corners found, ring: true)", (12, 588), 0.66)
    text(f, "arm filled from the twin, goes to RoboKudo", (652, 588), 0.66)
    text(f, "from above, orange: outline of the twin", (1292, 588), 0.66)
    for x in (638, 1278):
        f[562:, x : x + 4] = 255
    f[560:563] = 255
    f[:560, 958:962] = 255
    return f


math_fov = np.radians(45)


def above_empty(c):
    keep = tw.d.flexvert_xpos.copy()
    tw.d.flexvert_xpos[:] = [0, 0, -3]
    sh = tw.m.light_castshadow.copy()
    f = tw.above(c)
    tw.d.flexvert_xpos[:] = keep
    return f


if still:
    imageio.imwrite(
        out,
        np.vstack(
            [
                np.hstack(
                    [
                        cv2.resize(frame(t), (960, 540), interpolation=cv2.INTER_AREA)
                        for t in still[i : i + 2]
                    ]
                )
                for i in range(0, len(still), 2)
            ]
        ),
    )
    sys.exit()
w_ = imageio.get_writer(out, fps=25, codec="libx264", quality=8, macro_block_size=8)
for t in np.arange(max(T[0], 2.0), T[-1], 1 / 25):
    w_.append_data(frame(t))
w_.close()
