"""
Pictures of garments, tables and rooms with a robot's arm, people and things put into
them.
"""

import cv2, glob, numpy as np, os, random, torch

cv2.setNumThreads(0)
H = os.path.expanduser("~/datasets/")
W0, H0 = 640, 480
TEST_BAGS = ("thesis_liam_fast_2", "fp_holding")


def cache(files, out, n=800):
    os.makedirs(out, exist_ok=True)
    r = []
    for i, f in enumerate(files):
        o = f"{out}/{i:05d}.jpg"
        if not os.path.exists(o):
            a = cv2.imread(f)
            if a is None:
                continue
            s = n / max(a.shape[:2])
            cv2.imwrite(
                o,
                cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                if s < 1
                else a,
                [1, 92],
            )
        r.append(o)
    return r


def rooms():
    """
    Pictures without people.
    """
    import json

    R = H + "coco_val2017/"
    o = "work/bg_rooms.json"
    if not os.path.exists(o):
        j = json.load(open(R + "instances_val2017.json"))
        w = {a["image_id"] for a in j["annotations"] if a["category_id"] == 1}
        json.dump(
            [R + "val2017/" + i["file_name"] for i in j["images"] if i["id"] not in w],
            open(o, "w"),
        )
    return json.load(open(o))


def recolor(a, r, black=None):
    """
    A garment in another colour, its folds kept.
    """
    l = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    u = r.random() if black is None else (0.0 if black else 1.0)
    c = (
        r.uniform(8, 38) * np.ones(3) * r.uniform(0.8, 1.25, 3)
        if u < 0.5
        else r.uniform(150, 245) * np.ones(3)
        if u < 0.62
        else r.uniform(20, 230, 3)
    )
    m = max(np.median(l[l > 4]) if (l > 4).any() else 1, 20)
    t = np.clip(
        (np.arange(256, dtype=np.float32)[:, None] / m) ** r.uniform(0.7, 1.3) * c,
        0,
        255,
    ).astype(np.uint8)
    return cv2.LUT(cv2.merge([l.astype(np.uint8)] * 3), t[None])


def files():
    tr = sorted(
        glob.glob(H + "artf_clothes/full/aRTFClothes/train/**/*.*", recursive=True)
    )
    te = [
        f
        for f in sorted(
            glob.glob(H + "artf_clothes/full/aRTFClothes/test/**/*.*", recursive=True)
        )
    ]
    val = [
        f for f in te if any(f"location_{k}/" in f for k in (7, 8, 9))
    ]  # places that occur in no training picture
    ph = sorted(
        glob.glob(H + "garment_2fold_nm/photoreal/**/*.jpg", recursive=True)
        + glob.glob(H + "garment_2fold_nm/photoreal/**/*.png", recursive=True)
    )
    random.Random(0).shuffle(ph)
    real = sorted(glob.glob("work/labels/*.png"))
    bag = lambda f: os.path.basename(f)[:-10]
    hand = lambda f: bag(f) == "thesis_liam_fast_3" and int(f[-9:-4]) >= 1185
    return dict(
        train=cache(tr, "work/bg_train"),
        val=cache(val, "work/bg_val"),
        photo=cache(
            [f for f in ph if "mask" not in f and "/images/" in f][:4000],
            "work/bg_photo",
            640,
        ),
        real_train=[f for f in real if bag(f) not in TEST_BAGS and not hand(f)],
        real_test=[f for f in real if bag(f) in TEST_BAGS],
        sim=sorted(glob.glob("work/simarms/*.png")),
        people=[
            f
            for f, k in zip(
                sorted(glob.glob("work/people/*.png")), np.load("work/skin.npy")
            )
            if k > 0.2
        ],
        garments=sorted(glob.glob("work/garments/*.png")),
        rooms=rooms(),
        things=sorted(glob.glob("work/things/*.png")),
    )


def tone(a, r, strong=1.0, near=None):
    """
    Other light: a table for each channel.

    near: how bright the result is to be on average
    """
    g = (1 + strong * r.uniform(-0.35, 0.35)) * (1 + strong * r.uniform(-0.12, 0.12, 3))
    m = a[::16, ::16].reshape(-1, 3).mean(0) * g
    c = 1 + strong * r.uniform(-0.25, 0.3)
    k = 1.0 if near is None else np.clip((near + 90) / 220, 0.6, 1.3)
    x = np.arange(256, dtype=np.float32)[:, None]
    t = np.clip(((x * g - m) * c + m) * k, 0, 255).astype(np.uint8)
    return cv2.LUT(a, t[None])


NOISE = (
    (
        np.random.default_rng(0).normal(0, 1, (8, H0, W0, 3))
        * np.linspace(1, 9, 8)[:, None, None, None]
    )
    .round()
    .astype(np.int16)
)


class Scenes(torch.utils.data.Dataset):
    def __init__(s, F, n, size=(320, 240), val=False):
        s.F, s.n, s.size, s.val = F, n, size, val
        k = len(F["people"])
        s.people = F["people"][int(0.85 * k) :] if val else F["people"][: int(0.85 * k)]
        s.sim = F["sim"][-300:] if val else F["sim"][:-300]
        s.real = F["real_test"] if val else F["real_train"]

    def __len__(s):
        return s.n

    def background(s, r):
        if s.val:
            f = s.F["val"]
            a = cv2.imread(f[r.integers(len(f))])
        else:
            u = r.random()
            f = s.F["train"] if u < 0.45 else s.F["photo"] if u < 0.72 else s.F["rooms"]
            a = cv2.imread(f[r.integers(len(f))])
        h, w = a.shape[:2]
        z = max(W0 / w, H0 / h) * r.uniform(1.0, 1.5)
        a = cv2.resize(a, (int(np.ceil(w * z)), int(np.ceil(h * z))))
        y, x = r.integers(a.shape[0] - H0 + 1), r.integers(a.shape[1] - W0 + 1)
        a = a[y : y + H0, x : x + W0]
        return a[:, ::-1].copy() if r.random() < 0.5 else a.copy()

    def paste(s, a, fg, alpha, r):
        k = cv2.GaussianBlur(alpha, (3, 3), r.uniform(0.4, 1.1))
        q = tone(
            np.ascontiguousarray(fg),
            r,
            0.7,
            a[::16, ::16].mean() if r.random() < 0.5 else None,
        )
        if r.random() < 0.5:
            dx, dy = r.integers(-5, 5, 2)
            sh = cv2.resize(
                cv2.GaussianBlur(
                    np.roll(
                        cv2.resize(
                            alpha, (W0 // 8, H0 // 8), interpolation=cv2.INTER_AREA
                        ),
                        (dy, dx),
                        (0, 1),
                    ),
                    (0, 0),
                    r.uniform(0.6, 2.5),
                ),
                (W0, H0),
            ) * np.float32(r.uniform(0.1, 0.5))
            a = cv2.blendLinear(a, np.zeros_like(a), 1 - sh, sh)
        return cv2.blendLinear(a, q, 1 - k, k)

    def robot(s, r):
        if r.random() < (0.5 if s.val else 0.45):
            f = s.real[r.integers(len(s.real))]
            m = cv2.imread(f, 0)
            g = cv2.imread(f.replace("labels", "real"))
            M = cv2.erode(m, np.ones((3, 3), np.uint8))
            J = cv2.imread(f.replace("labels", "joints"), 0)
        else:
            q = cv2.imread(s.sim[r.integers(len(s.sim))], -1)
            g, M = q[..., :3], q[..., 3]
            J = M
            k = int(r.integers(1, 5))
            J = (cv2.dilate if r.random() < 0.5 else cv2.erode)(
                J, np.ones((k, k), np.uint8)
            )
            J = cv2.warpAffine(
                J,
                np.float32([[1, 0, r.uniform(-9, 9)], [0, 1, r.uniform(-9, 9)]]),
                (W0, H0),
                borderMode=cv2.BORDER_REPLICATE,
            )
        c = (W0 / 2, H0 / 2)
        A = cv2.getRotationMatrix2D(c, r.uniform(-12, 12), r.uniform(0.85, 1.35))
        A[:, 2] += r.uniform(-60, 60, 2)
        g = cv2.warpAffine(g, A, (W0, H0), borderMode=cv2.BORDER_REPLICATE)
        M, J = (
            cv2.warpAffine(
                x, A, (W0, H0), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE
            )
            for x in (M, J)
        )
        if r.random() < 0.5:
            g, M, J = cv2.flip(g, 1), cv2.flip(M, 1), cv2.flip(J, 1)
        return g, (M > 127).astype(np.float32), (J > 127).astype(np.float32)

    def cutout(s, f, r, lo, hi, border):
        q = cv2.imread(f, -1)
        h, w = q.shape[:2]
        z = r.uniform(lo, hi) * W0 / max(h, w)
        a = r.uniform(-180, 180)
        A = cv2.getRotationMatrix2D((w / 2, h / 2), a, z)
        t = r.uniform([0, 0], [W0, H0])
        if border:
            e = r.integers(4)
            t = np.array(
                [
                    [r.uniform(0, W0), 0],
                    [r.uniform(0, W0), H0],
                    [0, r.uniform(0, H0)],
                    [W0, r.uniform(0, H0)],
                ][e]
            ) + r.uniform(-40, 40, 2)
        A[:, 2] += t - [w / 2, h / 2]
        q = cv2.warpAffine(q, A, (W0, H0))
        return q[..., :3], (q[..., 3] > 127).astype(np.float32)

    def __getitem__(s, i):
        r = np.random.default_rng((7, i) if s.val else None)
        u = r.random()
        robot, person, J = (np.zeros((H0, W0), np.float32) for _ in range(3))
        if not s.val and u < 0.18:
            f = s.real[r.integers(len(s.real))]
            a = cv2.imread(f.replace("labels", "real"))
            robot = (cv2.imread(f, 0) > 127).astype(np.float32)
            J = (cv2.imread(f.replace("labels", "joints"), 0) > 127).astype(np.float32)
            z = r.uniform(1, 1.4)
            A = cv2.getRotationMatrix2D(
                (r.uniform(200, 440), r.uniform(150, 330)), r.uniform(-10, 10), z
            )
            a = cv2.warpAffine(a, A, (W0, H0), borderMode=cv2.BORDER_REFLECT)
            robot, J = (
                cv2.warpAffine(
                    x,
                    A,
                    (W0, H0),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_REFLECT,
                )
                for x in (robot, J)
            )
        else:
            a = s.background(r)
        if not s.val and r.random() < 0.45:
            f = s.F["garments"][r.integers(len(s.F["garments"]))]
            g, m = s.cutout(f, r, 0.45, 1.5, False)
            g = recolor(g, r) if r.random() < 0.7 else g
            m = m * (1 - cv2.dilate(robot, np.ones((3, 3), np.uint8)))
            a = s.paste(a, g, m, r)
        for _ in range(r.integers(0, 3)):  # things that are not in the way
            if r.random() < 0.4:
                g, m = s.cutout(
                    s.F["things"][r.integers(len(s.F["things"]))], r, 0.12, 0.35, False
                )
                a = s.paste(a, g, m, r)
                robot *= 1 - m
        if robot.sum() == 0 and r.random() < 0.62:
            g, m, J = s.robot(r)
            a = s.paste(a, g, m, r)
            robot = m
        if r.random() < 0.35:
            g, m = s.cutout(
                s.people[r.integers(len(s.people))], r, 0.5, 2.2, r.random() < 0.8
            )
            a = s.paste(a, g, m, r)
            person = m
            robot = robot * (1 - m)
        if not s.val:
            a = tone(a, r)
            if r.random() < 0.25:
                k = int(r.integers(1, 4)) * 2 + 1
                a = cv2.blur(a, (k, 1) if r.random() < 0.5 else (1, k))
            if r.random() < 0.5:
                a = cv2.add(a, NOISE[r.integers(len(NOISE))], dtype=cv2.CV_8U)
            if r.random() < 0.08:
                a = cv2.cvtColor(
                    cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
                )
        w, h = s.size
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
        y = np.stack(
            [
                cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
                for x in (robot, person, J)
            ]
        )
        y[2] *= 1.0 if s.val else float(r.random() > 0.25)
        return torch.from_numpy(
            np.dstack([a[..., ::-1], (y[2] * 255).astype(np.uint8)]).copy()
        ).permute(2, 0, 1), torch.from_numpy(y[:2])


if __name__ == "__main__":
    F = files()
    print({k: len(v) for k, v in F.items()})
    import time

    o = []
    for val in (False, True):
        D = Scenes(F, 100, val=val)
        t = time.time()
        q = [D[i] for i in range(12)]
        print("ms each", 1000 * (time.time() - t) / 12)
        for a, y in q[:12]:
            j_ = a[3].numpy()
            a = a.permute(1, 2, 0).numpy()[..., 2::-1].copy()
            [
                cv2.drawContours(
                    a,
                    cv2.findContours(
                        (j_ > 127).astype(np.uint8),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_NONE,
                    )[0],
                    -1,
                    (0, 255, 255),
                    1,
                )
            ]
            [
                cv2.drawContours(
                    a,
                    cv2.findContours(
                        (y[c].numpy() > 0.5).astype(np.uint8),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_NONE,
                    )[0],
                    -1,
                    col,
                    1,
                )
                for c, col in ((0, (0, 0, 255)), (1, (0, 255, 0)))
            ]
            o.append(a)
    cv2.imwrite(
        "work/scenes.jpg", np.vstack([np.hstack(o[i : i + 6]) for i in range(0, 24, 6)])
    )
