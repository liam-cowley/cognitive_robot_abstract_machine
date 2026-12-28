"""
score.py NAME size width [w h]: on pictures of recordings and places never trained on.
"""

import sys, time
from network import *
from scenes import *

name, size, width = sys.argv[1], sys.argv[2], float(sys.argv[3])
wh = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (320, 240)
n = ObstructionNet(size, width, weights=False)
n.load_state_dict(torch.load(f"work/{name}.pt"))
n = n.cuda().eval().half().to(memory_format=torch.channels_last)
n.d = n.d.half()
F_ = files()
show = []


@torch.inference_mode()
def run(a, j=None):
    """
    A BGR picture of 640x480, and where the joints put the robot, to two masks of the
    same size.
    """
    x = (
        torch.from_numpy(
            np.dstack(
                [
                    a[..., ::-1],
                    np.zeros(a.shape[:2], np.uint8)
                    if j is None
                    else j.astype(np.uint8) * 255,
                ]
            )
        )
        .cuda(non_blocking=True)
        .permute(2, 0, 1)[None]
        .float()
    )
    x = (
        F.interpolate(x, wh[::-1], mode="area")
        .half()
        .contiguous(memory_format=torch.channels_last)
    )
    p = n(x)
    p = F.interpolate(p.float(), (480, 640), mode="bilinear")
    return (p[0] > 0).cpu().numpy()


def stats(P, Y):
    i = np.array([(p & y).sum() for p, y in zip(P, Y)])
    u = np.array([(p | y).sum() for p, y in zip(P, Y)])
    y = np.array([q.sum() for q in Y])
    p = np.array([q.sum() for q in P])
    k = y > 1000
    return (
        "IoU %.3f (worst 5%% %.2f) | missed %.1f %% | beside %.1f %% | false alarms %.0f %% of %d pictures without"
        % (
            (i / np.maximum(u, 1))[k].mean(),
            np.percentile((i / np.maximum(u, 1))[k], 5),
            100 * ((y - i)[k] / y[k]).mean(),
            100 * ((p - i)[k] / y[k]).mean(),
            100 * (p[~k] > 1500).mean() if (~k).any() else 0,
            (~k).sum(),
        )
    )


real = [
    (
        cv2.imread(f.replace("labels", "real")),
        cv2.imread(f, 0) > 127,
        cv2.imread(f.replace("labels", "joints"), 0) > 127,
    )
    for f in F_["real_test"]
]
R = [run(a, j) for a, _, j in real]
print(
    name,
    "real recordings, with joints   :",
    stats([r[0] for r in R], [y for _, y, _ in real]),
)
print(
    name,
    "real recordings, joints + inside:",
    stats(
        [
            r[0]
            | (
                cv2.erode(
                    j.astype(np.uint8), np.ones((21, 21), np.uint8), borderValue=1
                )
                > 0
            )
            for r, (_, _, j) in zip(R, real)
        ],
        [y for _, y, _ in real],
    ),
)
print(
    name,
    "real recordings, picture only  :",
    stats([run(a)[0] for a, _, _ in real], [y for _, y, _ in real]),
)
print(
    name,
    "real recordings, person wrongly: %.2f %% of the picture"
    % (100 * np.mean([r[1].mean() for r in R])),
)
D = Scenes(F_, 500, (640, 480), val=True)
q = [D[i] for i in range(500)]
A = [x[:3].permute(1, 2, 0).numpy()[..., ::-1].copy() for x, _ in q]
C = [run(a, x[3].numpy() > 127) for a, (x, _) in zip(A, q)]
for c, w in ((0, "robot "), (1, "person")):
    print(
        name,
        "over real garments,",
        w,
        "       :",
        stats([r[c] for r in C], [y[c].numpy() > 0.5 for _, y in q]),
    )
r_ = np.random.default_rng(1)
G = [cv2.imread(f, -1) for f in sorted(glob.glob("work/garments_val/*.png"))]
G = [
    (
        cv2.resize(g[..., :3], (640, 480)),
        cv2.resize(g[..., 3], (640, 480), interpolation=cv2.INTER_NEAREST) > 0,
    )
    for g in G
]
W = []
for w, black in (("as it is", 0), ("black", 1)):
    o = []
    for a, m in G:
        b = np.where(m[..., None], recolor(a, r_, True), a) if black else a
        p = run(b)
        o.append((p.any(0) & m).sum() / m.sum())
        W.append((o[-1], b, p))
    o = np.array(o)
    print(
        name,
        "garment with nothing over it, %-8s: %.2f %% removed on average, more than 5 %% in %.1f %% of %d pictures"
        % (w, 100 * o.mean(), 100 * (o > 0.05).mean(), len(o)),
    )
T = []
a, _, j0 = real[0]
for _ in range(300):
    torch.cuda.synchronize()
    t = time.perf_counter()
    run(a, j0)
    T.append(time.perf_counter() - t)
print(
    name,
    "%.2f ms a picture, %.2f million weights"
    % (1000 * np.median(T[50:]), sum(p.numel() for p in n.parameters()) / 1e6),
)


def draw(a, r):
    a = a.copy()
    [
        cv2.drawContours(
            a,
            cv2.findContours(
                r[c].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )[0],
            -1,
            col,
            2,
        )
        for c, col in ((0, (0, 0, 255)), (1, (0, 255, 0)))
    ]
    return a


extra = [
    cv2.imread(f) for f in sorted(glob.glob("work/real/thesis_liam_fast_3_0*.png"))[-3:]
] + [
    cv2.resize(cv2.imread(f), (640, 480))
    for f in sorted(glob.glob(os.environ.get("LAB_PICTURES", "") + "/*"))[:3]
    if cv2.imread(f) is not None
]
S = (
    [draw(real[i][0], R[i]) for i in np.linspace(0, len(real) - 1, 6).astype(int)]
    + [draw(A[i], C[i]) for i in range(12)]
    + [draw(b, p) for _, b, p in sorted(W, key=lambda x: -x[0])[:6]]
    + [draw(cv2.resize(e, (640, 480)), run(cv2.resize(e, (640, 480)))) for e in extra]
)
S += [np.zeros_like(S[0])] * (-len(S) % 6)
cv2.imwrite(
    f"work/{name}.jpg",
    cv2.resize(
        np.vstack([np.hstack(S[i : i + 6]) for i in range(0, len(S), 6)]),
        None,
        fx=0.5,
        fy=0.5,
        interpolation=cv2.INTER_AREA,
    ),
)
