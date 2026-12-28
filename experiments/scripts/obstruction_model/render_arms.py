"""
The HSR's arm as its head camera sees it, in many postures: cut-outs with their outline.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import sys, numpy as np, mujoco, cv2
from robot_mask import RobotMask

rng = np.random.default_rng(int(sys.argv[2]))
N = int(sys.argv[1])
os.makedirs("work/simarms", exist_ok=True)
m = mujoco.MjModel.from_binary_path(os.environ["HSR_SCENE"])
d = mujoco.MjData(m)
m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
cam = 0
M = RobotMask(m, cam)
m.geom_group[~M.geoms] = 5
o = mujoco.MjvOption()
mujoco.mjv_defaultOption(o)
o.geomgroup[5] = 0
o.flags[
    [
        int(f)
        for f in (
            mujoco.mjtVisFlag.mjVIS_FLEXFACE,
            mujoco.mjtVisFlag.mjVIS_FLEXSKIN,
            mujoco.mjtVisFlag.mjVIS_FLEXEDGE,
            mujoco.mjtVisFlag.mjVIS_FLEXVERT,
        )
    ]
] = 0
R = mujoco.Renderer(m, 480, 640)
J = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
names = [
    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "" for j in range(m.njnt)
]
body = [
    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
    for g in range(m.ngeom)
]
hand = [
    g
    for g in range(m.ngeom)
    if M.geoms[g]
    and any(k in body[g] for k in ("distal", "proximal", "finger", "spring"))
]
base = [
    g
    for g in range(m.ngeom)
    if M.geoms[g] and any(k in body[g] for k in ("base", "bumper", "wheel"))
]
joints = [
    g
    for g in range(m.ngeom)
    if M.geoms[g] and any(k in body[g] for k in ("wrist_flex", "arm_flex"))
]
rgba = m.geom_rgba.copy()
mat = m.geom_matid.copy()
tool = [
    b
    for b in range(m.nbody)
    if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").endswith(
        "hand_gripper_tool_frame"
    )
][0]
light = (
    m.light_diffuse.copy(),
    m.vis.headlight.diffuse.copy(),
    m.vis.headlight.ambient.copy(),
    m.vis.headlight.specular.copy(),
)
n = 0
JN = {
    k: next(x for x in names if x.endswith(k))
    for k in (
        "arm_lift_joint",
        "arm_flex_joint",
        "arm_roll_joint",
        "wrist_flex_joint",
        "wrist_roll_joint",
        "head_pan_joint",
        "head_tilt_joint",
        "hand_motor_joint",
    )
}
while n < N:
    q = dict(
        arm_lift_joint=rng.uniform(0, 0.69),
        arm_flex_joint=rng.uniform(-2.6, 0),
        arm_roll_joint=rng.uniform(-2, 3.6),
        wrist_flex_joint=rng.uniform(-1.9, 1.2),
        wrist_roll_joint=rng.uniform(-1.9, 3.6),
        head_pan_joint=rng.uniform(-0.8, 0.9),
        head_tilt_joint=rng.uniform(-1.4, -0.1),
        hand_motor_joint=rng.uniform(-0.5, 1.2),
    )
    for k, v in q.items():
        d.qpos[J(JN[k])] = v
    for k in names:
        if k.endswith(("hand_l_proximal_joint", "hand_r_proximal_joint")):
            d.qpos[J(k)] = q["hand_motor_joint"]
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)
    mk = M(d, 1)
    f = mk.mean()
    if not 0.03 < f < 0.65:
        continue
    mujoco.mj_forward(m, d)
    m.geom_rgba[:] = rgba
    m.geom_matid[:] = mat
    if rng.random() < 0.85:
        c = rng.uniform(0.01, 0.09)
        m.geom_rgba[hand] = [c, c, c * 1.1, 1]
        m.geom_matid[hand] = -1
    if rng.random() < 0.6:
        c = rng.uniform(0.01, 0.12)
        m.geom_rgba[base] = [c, c, c, 1]
        m.geom_matid[base] = -1
    m.light_diffuse[:] = light[0] * rng.uniform(0.3, 1.3) * rng.uniform(0.85, 1.15, 3)
    m.vis.headlight.diffuse[:] = rng.uniform(0.1, 0.6)
    m.vis.headlight.ambient[:] = rng.uniform(0.1, 0.5)
    m.vis.headlight.specular[:] = rng.uniform(0, 0.5)
    R.update_scene(d, cam, o)
    a = R.render()
    cv2.imwrite(
        "work/simarms/%s_%05d.png" % (sys.argv[2], n),
        np.dstack([a[..., ::-1], mk.astype(np.uint8) * 255]),
    )
    n += 1
