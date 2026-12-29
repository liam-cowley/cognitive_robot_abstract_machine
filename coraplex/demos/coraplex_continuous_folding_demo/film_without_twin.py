"""
film_without_twin.py RUN OUT.mp4 [still=1,2,3]: the run, the picture RoboKudo gets, and
the shirt from above.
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


a, PICS = pickle.load(open(run + "/moments.pkl", "rb"))
C = np.memmap(run + "/cloth.i16", np.int16, mode="r").reshape(-1, 50000, 3)
T = np.array([x[0] for x in a])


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


real = Scene(run + "/scene.mjb")

main = cam((-0.2, 0.74, 0.80), 1.6, 100, -55)
real.r.close()
real.m.vis.global_.offwidth, real.m.vis.global_.offheight = 1280, 1080
real.r = mujoco.Renderer(real.m, 1080, 1280)


def frame(t):
    i = int(np.clip(np.searchsorted(T, t), 1, len(T) - 1))
    u = np.clip((t - T[i - 1]) / (T[i] - T[i - 1]), 0, 1)
    P = lambda i: C[i] / 32000.0 + [0.23, 0.33, 0.8]
    real.show((1 - u) * a[i - 1][1] + u * a[i][1], (1 - u) * P(i - 1) + u * P(i))
    f = np.zeros((1080, 1920, 3), np.uint8)
    f[:, :1280] = real.draw(main)
    seen = PICS.get(a[i][3])
    if seen is not None:
        seen = cv2.resize(np.asarray(seen)[..., :3], (640, 480))
        if "hand camera" in a[i][2][0]:
            r, g, b = np.moveaxis(seen.astype(int), -1, 0)
            pink = ((r - g > 60) & (b - g > 60) & (r > 120)).astype(np.uint8)
            seen[cv2.dilate(pink, np.ones((5, 5), np.uint8)) > 0] = (255, 0, 255)
        f[60:540, 1280:] = seen
    f[600:, 1280:] = real.above(cam((-0.27, 0.80, 0.76), 0.95, 180, -89))
    l = a[i][2]
    text(f, "%4.1f s   %s" % (t, l[0]), (16, 40), 0.95)
    text(
        f,
        "hand camera, pink: outline found"
        if "hand camera" in l[0]
        else "head camera, before and after folds",
        (1292, 40),
        0.75,
    )
    text(f, "from above, robot hidden", (1292, 585), 0.75)
    f[:, 1278:1282] = 255
    f[546:550, 1280:] = 255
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
