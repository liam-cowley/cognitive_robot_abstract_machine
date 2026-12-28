"""
The twin: the same lab and robot with a T-shirt of 2,000 points, beside the 'real' scene
of 50,000.

It is told only what a real robot would know: its joints, that its gripper closed on
cloth or opened, where RoboKudo sees the hem corners at the start, and the outline of
the cloth the camera sees afterwards. twin_server.py OUT SOCKET | twin_server.py OUT
replay COMMANDS   (does the same again and measures how long it takes)
"""

import os, sys
from pathlib import Path

os.environ["PINS"] = "1"
WHERE = sys.argv[2]
REST = sys.argv[3:]
sys.argv = sys.argv[:2]
from fold_demo import *
import torch
from nedo.state import State
from scipy.spatial import cKDTree

m, d = S._mj_model, S._mj_data
O = mujoco.mjtObj
FLEX = range(m.nflex)
robot_geoms = RobotMask(
    m, mujoco.mj_name2id(m, O.mjOBJ_CAMERA, mount.name), CW, CH
).geoms
camera_id = mujoco.mj_name2id(m, O.mjOBJ_CAMERA, mount.name)
V = {l.name: v for l, v in VERTEX.items()}
m.vis.global_.offwidth, m.vis.global_.offheight = (
    max(CW, m.vis.global_.offwidth),
    max(CH, m.vis.global_.offheight),
)
m.geom_group[robot_geoms] = 5
view = mujoco.MjvOption()
mujoco.mjv_defaultOption(view)
view.geomgroup[5] = 0
m.flex_rgba[:] = [0.6, 0.6, 0.6, 1]  # it does not know the colour
R = mujoco.Renderer(m, CH, CW)
D = mujoco.Renderer(m, CH, CW)
D.enable_depth_rendering()
G = mujoco.Renderer(m, CH, CW)
G.enable_segmentation_rendering()


class Twin:
    def __init__(s):
        s.placed = False
        s.held = False
        s.kept = []
        s.next = 0.0
        s.off = []

    def _put(s, positions, velocities=None):
        engine.positions = positions
        engine.velocities = (
            np.zeros_like(positions) if velocities is None else velocities
        )
        engine._state = State(
            engine._to_nedo_points(points=positions),
            engine._to_tensor(values=engine.velocities @ engine.nedo_R_world.T),
        )
        engine._last_displacements = engine._state.velocity * engine.step_size
        engine._is_at_rest = False
        engine._start_observing()
        engine.show_cloth(model=m, data=d)

    def pose(s, t, qpos):
        d.time = t
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        engine.show_cloth(model=m, data=d)

    def place(s, t, qpos, seen):
        """
        Lays the T-shirt so that its hem corners are where RoboKudo sees them.
        """
        s.pose(t, qpos)
        a = np.array([start[V[l]][:2] for l in seen])
        b = np.array([seen[l] for l in seen])
        ca, cb = a.mean(0), b.mean(0)
        H = (a - ca).T @ (b - cb)
        r = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        M = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
        p = start.copy()
        p[:, :2] = (p[:, :2] - ca) @ M.T + cb
        p[:, 2] += 0.001
        engine.simulated_time = t
        s._put(p)
        engine._geom_poses = engine._poses_of_every_geom(data=d)
        engine._geom_poses_one_step_ago = engine._geom_poses
        engine._choose_colliders(model=m, data=d, distance=engine.collider_distance)
        s.placed = True
        return "turned by %.1f degrees, corners left off by cm %s" % (
            np.degrees(r),
            (100 * np.linalg.norm((a - ca) @ M.T + cb - b, axis=1)).round(1),
        )

    def step(s, t, qpos):
        s.pose(t, qpos)
        if not s.placed:
            return
        engine.advance(model=m, data=d)
        if t >= s.next:
            s.kept.append((t, engine.positions.astype(np.float32), qpos.copy()))
            s.next = t + 0.04 - 1e-6

    def grip(s, radius=0.018, least=5):
        X = d.xmat[TOOL].reshape(3, 3)
        c = X @ GRASP + d.xpos[TOOL]
        q = np.linalg.norm(engine.positions - c, axis=1)
        near = np.argsort(q)
        n = max(least, int((q < radius).sum()))
        r = float(q[near[n - 1]]) + 1e-6
        if r > 0.08:
            return "no cloth near the fingers, %.1f cm away" % (100 * q.min())
        d.flexvert_xpos[:] = engine.positions
        S.pin_flex_vertices(
            flex_name=sheet.name, body_name=TOOL_NAME, body_P_centre=GRASP, radius=r
        )
        s.held = True
        return "%d points held, the farthest %.1f cm from the fingertips" % (n, 100 * r)

    def release(s):
        if s.held:
            S.unpin_flex_vertices(flex_name=sheet.name)
        s.held = False

    def press(s):
        """
        The fingertips press the packet onto the table and take it along.
        """
        engine.friction_of_bodies[TABLE] = 0.25
        return s.grip(radius=0.03, least=8)

    def lift(s):
        engine.friction_of_bodies[TABLE] = TABLE_FRICTION
        engine._apply_grips()
        s.release()

    def outline(s):
        """:return: the edge of the cloth that lies on the table, from above, 5 mm apart"""
        p = engine.positions
        F = np.asarray(sheet.starting_surface.faces)
        q = p[F]
        low = (q[..., 2].max(1) < TOP + 0.06) & (q[..., 0].min(1) < 0.0)
        im = np.zeros((560, 760), np.uint8)
        c = np.rint((q[low][..., 1::-1] - [-0.10, -0.62]) / 0.002 * 8).astype(np.int32)
        cv2.fillPoly(im, [], 1)
        [cv2.fillConvexPoly(im, x, 1, shift=3) for x in c]
        k, _ = cv2.findContours(im, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not k:
            return np.zeros((0, 2))
        k = max(k, key=cv2.contourArea)[::3, 0]
        return k[:, ::-1] * 0.002 + [-0.62, -0.10]

    def correct(s, seen, most=0.004, turn=math.radians(1.0)):
        """
        Moves the cloth on the table a little towards the outline the camera sees, as a
        whole.
        """
        o = s.outline()
        seen = np.asarray(seen)
        if not s.placed or s.held or len(o) < 30 or len(seen) < 25:
            return None
        tree = cKDTree(o)
        r, shift = 0.0, np.zeros(2)
        c = engine.positions[:, :2].mean(0)
        for _ in range(
            12
        ):  # the seen points are fitted to the twin's outline; the twin moves the other way
            M = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
            q = (seen - c) @ M.T + c + shift
            e, i = tree.query(q)
            k = e < max(0.012, 1.5 * np.median(e))
            k &= e < 0.06
            if k.sum() < 20:
                return None
            a, b = q[k] - c, o[i[k]] - c
            ca, cb = a.mean(0), b.mean(0)
            H = (a - ca).T @ (b - cb)
            dr = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
            dM = np.array([[np.cos(dr), -np.sin(dr)], [np.sin(dr), np.cos(dr)]])
            shift = dM @ (shift) + cb - dM @ ca
            r += dr
        s.off.append(
            (
                d.time,
                100 * float(np.linalg.norm(shift)),
                float(np.degrees(r)),
                100 * float(np.median(e)),
            )
        )
        g = np.clip(-r * 0.5, -turn, turn)
        v = -shift * 0.5
        n = np.linalg.norm(v)
        v *= min(1, most / max(n, 1e-9))
        M = np.array([[np.cos(g), -np.sin(g)], [np.sin(g), np.cos(g)]])
        p = engine.positions.copy()
        w = np.clip((TOP + 0.05 - p[:, 2]) / 0.03, 0, 1)[:, None] if s.held else 1.0
        p[:, :2] += w * ((p[:, :2] - c) @ M.T + c + v - p[:, :2])
        if n > 0.002 or abs(r) > math.radians(0.7):
            s._put(p, engine.velocities)
        return s.off[-1][1:]

    def picture(s):
        """:return: what the camera would see without the robot: colour, depth, and where the cloth is"""
        R.update_scene(d, camera_id, view)
        D.update_scene(d, camera_id, view)
        G.update_scene(d, camera_id, view)
        return (
            R.render().copy(),
            D.render().copy(),
            (G.render()[..., 1] == int(O.mjOBJ_FLEX)),
        )

    def landmarks(s):
        return {l: engine.positions[v].tolist() for l, v in V.items()}


# the hand passes through the twin: what it pushes shows up in the outline the camera sees
from physics_simulators.nedo_cloth_engine import SceneColliders

g_ = SceneColliders.geoms_near
SceneColliders.geoms_near = staticmethod(
    lambda **k: (lambda x: x[~robot_geoms[x]])(np.asarray(g_(**k), dtype=int))
)
# an outline that does not fit is not believed
c_ = Twin.correct


def f_(s, seen):
    keep = (
        engine._state,
        engine.positions,
        engine.velocities,
        engine._last_displacements,
    )
    r = c_(s, seen)
    if r is not None and (r[2] > 0.8 or abs(r[1]) > 5 or r[0] > 4):
        (
            engine._state,
            engine.positions,
            engine.velocities,
            engine._last_displacements,
        ) = keep
        engine.show_cloth(model=m, data=d)
        return None
    return r


Twin.correct = f_
TOOL = mujoco.mj_name2id(m, O.mjOBJ_BODY, TOOL_NAME)
twin = Twin()


def finish():
    pickle.dump(
        dict(
            kept=twin.kept,
            off=twin.off,
            faces=np.asarray(sheet.starting_surface.faces),
            vertices=V,
        ),
        open(OUT / "twin.pkl", "wb"),
    )
    mujoco.mj_saveModel(m, str(OUT / "twin.mjb"))
    return True


if WHERE != "replay":
    from multiprocessing.connection import Listener

    commands = []
    with Listener(WHERE, family="AF_UNIX") as l:
        print("twin waits", flush=True)
        c = l.accept()
        while True:
            try:
                name, args = c.recv()
            except EOFError:
                break
            commands.append((name, args))
            try:
                r = getattr(twin, name)(*args) if name != "finish" else finish()
            except Exception as e:
                import traceback

                traceback.print_exc()
                r = e
            c.send(r)
    pickle.dump(commands, open(OUT / "commands.pkl", "wb"))
    print("twin ends, %d commands" % len(commands), flush=True)
else:
    commands = pickle.load(open(REST[0], "rb"))
    placed = next(i for i, c in enumerate(commands) if c[0] == "place")
    t0 = commands[placed][1][0]
    [getattr(twin, n)(*a) for n, a in commands[: placed + 1]]
    warm = [(n, a) for n, a in commands[placed + 1 :]]
    spent = {}
    began = time.perf_counter()
    late = []
    first = None
    for n, a in warm:
        if n == "finish":
            continue
        if n == "step" and first is None and a[0] > t0 + 0.5:
            first = (a[0], time.perf_counter())
            spent = {}
        t = time.perf_counter()
        getattr(twin, n)(*a)
        spent[n] = spent.get(n, 0) + time.perf_counter() - t
        end = a[0] if n == "step" else end if "end" in globals() else t0
        if first:
            late.append(time.perf_counter() - first[1] - (end - first[0]))
    T_ = end - first[0]
    print(
        "replay: %.2f x real time over %.1f s"
        % ((time.perf_counter() - first[1]) / T_, T_),
        {k: round(v / T_, 3) for k, v in spent.items()},
        flush=True,
    )
    x = late[0]
    worst = 0
    now = 0
    prev = late[0]
    for y in late:
        now = max(0, now + y - prev)
        prev = y
        worst = max(worst, now)
    print("replay: would lag behind by at most %.2f s" % worst, flush=True)
