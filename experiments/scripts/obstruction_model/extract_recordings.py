"""
Every STEPth picture of a recording with the depth picture, the joints and the camera's
pose nearest in time: extract.py OUT STEP BAG...
"""

import sys, os, cv2, numpy as np, bisect
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation as Ro

out, step = sys.argv[1], int(sys.argv[2])
os.makedirs(out, exist_ok=True)
S = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9


def M(t):
    m = np.eye(4)
    m[:3, :3] = Ro.from_quat(
        [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]
    ).as_matrix()
    m[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
    return m


for b in sys.argv[3:]:
    r = SequentialReader()
    r.open(StorageOptions(uri=b, storage_id=""), ConverterOptions("", ""))
    types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types()}
    rgb, dep, js, tf, static, info = [], [], [], {}, {}, None
    while r.has_next():
        n, d, _ = r.read_next()
        if n.endswith("image_rect_color/compressed"):
            m = deserialize_message(d, types[n])
            rgb.append((S(m.header), bytes(m.data), m.header.frame_id))
        elif n.endswith("compressedDepth"):
            m = deserialize_message(d, types[n])
            dep.append((S(m.header), bytes(m.data)))
        elif n == "/joint_states":
            m = deserialize_message(d, types[n])
            js.append((S(m.header), dict(zip(m.name, m.position))))
        elif n in ("/tf", "/tf_static"):
            for t in deserialize_message(d, types[n]).transforms:
                (tf if n == "/tf" else static).setdefault(t.child_frame_id, []).append(
                    (S(t.header), t.header.frame_id, M(t.transform))
                )
        elif n.endswith("camera_info") and info is None:
            info = deserialize_message(d, types[n])
    dep.sort(key=lambda x: x[0])
    js.sort(key=lambda x: x[0])
    [v.sort(key=lambda x: x[0]) for v in tf.values()]
    print(
        os.path.basename(b.rstrip("/")),
        len(rgb),
        len(dep),
        len(js),
        "K",
        None if info is None else np.round(info.k, 1).tolist(),
        "frame",
        rgb[0][2],
        "static",
        len(static),
        "tf",
        len(tf),
        flush=True,
    )
    near = lambda L, t: L[
        min(
            range(
                max(0, bisect.bisect([x[0] for x in L], t) - 1),
                min(len(L), bisect.bisect([x[0] for x in L], t) + 1),
            ),
            key=lambda i: abs(L[i][0] - t),
        )
    ]
    Jt = [x[0] for x in js]
    Dt = [x[0] for x in dep]
    pick = lambda L, T, t: L[
        min(
            (
                i
                for i in (bisect.bisect(T, t) - 1, bisect.bisect(T, t))
                if 0 <= i < len(L)
            ),
            key=lambda i: abs(T[i] - t),
        )
    ]

    def pose(frame, t):
        X = np.eye(4)
        for _ in range(40):
            L = tf.get(frame) or static.get(frame)
            if not L:
                break
            q = pick(L, [x[0] for x in L], t)
            X = q[2] @ X
            frame = q[1]
            if frame.endswith("base_footprint"):
                break
        return frame, X

    seen = set()
    name = os.path.basename(b.rstrip("/"))
    for i in range(0, len(rgb), step):
        t, data, frame = rgb[i]
        if t in seen:
            continue
        seen.add(t)
        im = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
        dt, dd = pick(dep, Dt, t)
        k = dd.find(b"\x89PNG")
        z = cv2.imdecode(np.frombuffer(dd[k:], np.uint8), cv2.IMREAD_UNCHANGED)
        q = pick(js, Jt, t)
        root, X = pose(frame, t)
        cv2.imwrite(f"{out}/{name}_{i:05d}.png", im)
        np.savez_compressed(
            f"{out}/{name}_{i:05d}.npz",
            depth=z,
            joints=np.array(list(q[1].items()), dtype=object),
            X=X,
            root=root,
            K=np.zeros(9) if info is None else np.array(info.k),
            off=[dt - t, q[0] - t],
        )
    print(
        "  kept",
        len(seen),
        "last: depth off %.3f s, joints off %.3f s, root %s" % (dt - t, q[0] - t, root),
        im.shape,
        z.shape,
        z.dtype,
        flush=True,
    )
