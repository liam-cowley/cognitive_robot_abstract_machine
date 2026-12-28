"""
Finds the posture nearest to the way from one posture to the next from which the head
camera sees the T-shirt well, from the robot's model alone.
"""

import itertools, math
import mujoco, numpy as np

BASE = ("hsrb_omni_drive_x", "hsrb_omni_drive_y", "hsrb_omni_drive_yaw")
ARM = (
    "arm_lift_joint",
    "arm_flex_joint",
    "arm_roll_joint",
    "wrist_flex_joint",
    "wrist_roll_joint",
)
HEAD = ("head_pan_joint", "head_tilt_joint")
SPEED = dict(
    zip(BASE + ARM + HEAD, (0.22, 0.22, 0.6, 0.15, 1.2, 1.9, 1.5, 1.5, 1.0, 1.0))
)  # the HSR's limits; the base keeps to a walking pace
FOV_Y = 2 * math.atan(240 / (320 / math.tan(1.01229 / 2)))


class Views:
    keep_clear = ((0.0, 0.02), (0.0, 1.18), (0.18, 1.45))

    def __init__(s, model, data, camera_body, top):
        s.m, s.top = model, top
        s.d = mujoco.MjData(model)
        s.d.qpos[:] = data.qpos
        s.cam = camera_body
        s.robot = np.array(
            [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
                for b in range(model.nbody)
            ]
        )
        s.adr = {
            n: model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in BASE + ARM + HEAD + ("torso_lift_joint",)
        }
        s.of_robot = np.array(
            [
                any(
                    k in n
                    for k in ("arm_", "wrist_", "hand_", "torso", "head_", "base_")
                )
                and "washing" not in n
                for n in s.robot
            ]
        )

    def read(s, data):
        return {
            n: float(data.qpos[a]) for n, a in s.adr.items() if n != "torso_lift_joint"
        }

    def place(s, q):
        for n, v in q.items():
            s.d.qpos[s.adr[n]] = v
        s.d.qpos[s.adr["torso_lift_joint"]] = q["arm_lift_joint"] / 2
        mujoco.mj_kinematics(s.m, s.d)

    def camera(s):
        b = mujoco.mj_name2id(s.m, mujoco.mjtObj.mjOBJ_BODY, s.cam)
        return s.d.xpos[b].copy(), s.d.xmat[b].reshape(3, 3).copy()

    def aim(s, q, p):
        """:return: the posture with the head turned so the camera looks at the point"""
        q = dict(q)
        for _ in range(6):
            s.place(q)
            X, R = s.camera()
            c = R.T @ (p - X)
            e = math.atan2(c[0], c[2]), math.atan2(c[1], math.hypot(c[0], c[2]))
            q["head_pan_joint"] = float(np.clip(q["head_pan_joint"] - e[0], -3.8, 1.7))
            q["head_tilt_joint"] = float(
                np.clip(q["head_tilt_joint"] - e[1], -1.5, 0.45)
            )
        s.place(q)
        return q

    def seen(s, points, margin=24):
        """:return: which points the camera sees past the robot's own arm, how high it is, how far from their middle and how steeply it looks down, for the posture placed last"""
        X, R = s.camera()
        c = (points - X) @ R
        f = 320 / math.tan(1.01229 / 2)
        u = c[:, :2] / c[:, 2:] * f + [320, 240]
        ok = (
            (c[:, 2] > 0)
            & (u > margin).all(1)
            & (u[:, 0] < 640 - margin)
            & (u[:, 1] < 480 - margin)
        )
        g = np.zeros(1, np.int32)
        skip = mujoco.mj_name2id(s.m, mujoco.mjtObj.mjOBJ_BODY, s.cam)
        for i in np.flatnonzero(ok):
            v = points[i] - X
            at = X.copy()
            left = 1.0
            while True:
                t = mujoco.mj_ray(s.m, s.d, at, v, None, 1, -1, g)
                if g[0] < 0 or t >= left - 0.02:
                    break
                b = s.m.geom_bodyid[g[0]]
                if s.of_robot[b] and "head" not in s.robot[b]:
                    ok[i] = False
                    break
                at = at + v * (t + 1e-3)
                left -= t + 1e-3
        m = points.mean(0) - X
        return (
            ok.mean(),
            X[2],
            np.linalg.norm(m[:2]),
            math.degrees(math.atan2(-m[2], np.linalg.norm(m[:2]))),
        )

    def lowest_hand(s):
        b = [i for i, n in enumerate(s.robot) if "hand_" in n or "wrist_" in n]
        return min(s.d.xpos[b][:, 2]) - 0.03

    def hand(s):
        return s.d.xpos[mujoco.mj_name2id(s.m, mujoco.mjtObj.mjOBJ_BODY, s.tool)].copy()

    @staticmethod
    def seconds(a, b):
        return max(
            max(
                abs(a[n] - b[n]) / SPEED[n] + (0.35 if abs(a[n] - b[n]) > 0.02 else 0)
                for n in a
                if n not in BASE[:2]
            ),
            math.hypot(a[BASE[0]] - b[BASE[0]], a[BASE[1]] - b[BASE[1]])
            / SPEED[BASE[0]],
        )

    def nearest(
        s,
        start,
        following,
        points,
        arms,
        xs,
        ys,
        yaws=(0.0,),
        least=0.97,
        verbose=False,
    ):
        """:return: the posture that sees at least `least` of the points and costs the least time on the way from `start` to `following`"""
        best = None
        n = 0
        m = points.mean(0)
        for x, y, yaw, arm in itertools.product(xs, ys, yaws, arms):
            q = dict(following)
            q.update(arm)
            q[BASE[0]] += x
            q[BASE[1]] += y
            q[BASE[2]] += yaw
            if (
                min(
                    math.hypot(q[BASE[0]] - a_, q[BASE[1]] - b_)
                    for a_, b_ in s.keep_clear
                )
                < 0.29
            ):
                continue  # the desk's front legs and the open washing machine
            q = s.aim(q, m)
            t = s.seconds(start, q) + s.seconds(
                q, {**following, **{h: q[h] for h in HEAD}}
            )
            if best and t >= best[0]:
                continue
            if s.lowest_hand() < s.top + 0.10:
                continue
            share, height, distance, down = s.seen(points)
            if verbose:
                print(
                    x,
                    y,
                    yaw,
                    arm,
                    "%.2f s, sees %.2f, camera %.2f m high, %.2f m away, %.0f deg down"
                    % (t, share, height, distance, down),
                )
            if share >= least and height >= 1.16 and down >= 35:
                best = (
                    t,
                    q,
                    dict(
                        share=round(float(share), 2),
                        height=round(float(height), 2),
                        distance=round(float(distance), 2),
                        down=round(down),
                    ),
                )
        return best
