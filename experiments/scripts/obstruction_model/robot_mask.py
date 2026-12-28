"""
Takes the robot's own arm out of the head camera's picture, so the keypoint detector
sees the whole T-shirt.
"""

import copy, numpy as np, cv2, mujoco


class RobotMask:
    """
    Which pixels show the robot, from its joints and its model alone.
    """

    def __init__(s, model, camera, w=640, h=480):
        s.m, s.camera = copy.copy(model), camera
        O = mujoco.mjtObj
        body = [
            mujoco.mj_id2name(model, O.mjOBJ_BODY, b) or "" for b in range(model.nbody)
        ]
        root = next(b for b, n in enumerate(body) if n.endswith("base_footprint"))
        mine = np.zeros(model.nbody, bool)
        mine[root] = True
        for b in range(root + 1, model.nbody):
            mine[b] = mine[model.body_parentid[b]]
        s.geoms = mine[model.geom_bodyid]
        s.m.geom_group[~s.geoms] = 5
        s.m.light_castshadow[:] = 0
        s.view = mujoco.MjvOption()
        mujoco.mjv_defaultOption(s.view)
        s.view.geomgroup[5] = 0
        s.view.flags[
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
        s.shown = np.isin(model.geom_group, (0, 1, 2)) & s.geoms
        s.r = mujoco.Renderer(s.m, h, w)
        s.r.enable_segmentation_rendering()
        s.r.scene.flags[int(mujoco.mjtRndFlag.mjRND_SHADOW)] = 0
        s.r.scene.flags[int(mujoco.mjtRndFlag.mjRND_REFLECTION)] = 0

    def __call__(s, d, grow=9):
        s.r.update_scene(d, s.camera, s.view)
        q = s.r.render()
        return cv2.dilate(
            (q[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)).astype(np.uint8),
            np.ones((grow, grow), np.uint8),
        ).astype(bool)


class TableMemory:
    """
    A picture of the tabletop from straight above, 2 mm a pixel, made of what the camera
    last saw of each place; what the arm hides now is taken from there.

    The cloth lies nearly flat, so one plane is enough
    """

    X0, Y0, NX, NY, CELL = -0.60, -0.10, 520, 760, 0.002

    def __init__(s, top, focal, w=640, h=480):
        s.top, s.K, s.size = (
            top,
            np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]]),
            (w, h),
        )
        s.color = np.zeros((s.NX, s.NY, 3), np.uint8)
        s.height = np.zeros((s.NX, s.NY), np.float32)
        s.known = np.zeros((s.NX, s.NY), bool)
        s.at = np.full((s.NX, s.NY), -1e9)

    def _to_picture(s, X):
        """
        Homography from cells (column along y, row along x) to pixels.
        """
        inv = np.linalg.inv(X)
        R, t = inv[:3, :3], inv[:3, 3]
        cells = np.array(
            [[0, s.CELL, s.X0], [s.CELL, 0, s.Y0], [0, 0, s.top + 0.005], [0, 0, 1.0]]
        )
        return s.K @ (np.c_[R, t] @ cells)

    def fill(s, rgb, depth, X, mask, t=0.0, oldest=1e9):
        """:param oldest: how long what the camera saw stays believable, in s. :return: colour and depth with the masked pixels from memory, and which of them are still unknown"""
        G = s._to_picture(X)
        n = (s.NY, s.NX)
        seen = cv2.warpPerspective(
            (~mask).astype(np.uint8),
            G,
            n,
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST,
            borderValue=0,
        ).astype(bool)
        if G[2] @ [s.NY / 2, s.NX / 2, 1] <= 0:
            return rgb, depth, mask
        c = cv2.warpPerspective(
            rgb, G, n, flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        )
        s.color[seen] = c[seen]
        s.known |= seen
        s.at[seen] = t
        v, u = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
        ray = (
            np.stack(
                [
                    (u - s.K[0, 2]) / s.K[0, 0],
                    (v - s.K[1, 2]) / s.K[1, 1],
                    np.ones(depth.shape),
                ],
                -1,
            )
            @ X[2, :3]
        )
        z = (X[2, 3] + ray * depth - s.top).astype(np.float32)
        q = cv2.warpPerspective(z, G, n, flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST)
        s.height[seen] = np.clip(q[seen], -0.05, 0.15)
        back = cv2.warpPerspective(s.color, G, s.size, flags=cv2.INTER_LINEAR)
        hz = cv2.warpPerspective(s.height, G, s.size, flags=cv2.INTER_NEAREST)
        ok = (
            cv2.warpPerspective(
                (s.known & (t - s.at <= oldest)).astype(np.uint8),
                G,
                s.size,
                flags=cv2.INTER_NEAREST,
            ).astype(bool)
            & mask
        )
        a, b = rgb.copy(), depth.copy()
        a[ok] = back[ok]
        b[ok] = ((s.top + hz - X[2, 3]) / np.where(abs(ray) < 1e-6, 1e-6, ray))[ok]
        return a, b, mask & ~ok
