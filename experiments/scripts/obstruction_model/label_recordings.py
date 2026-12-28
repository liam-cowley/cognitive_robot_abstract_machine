"""
Labels of the real pictures: the robot's drawn shapes where its joints put them, moved
to where the picture has its edges.
"""

import sys
from posed_robot import *

os.makedirs("work/labels", exist_ok=True)
F = sorted(x[:-4] for x in glob.glob("work/real/*.png"))
n = 0
sheet = []
for f in F:
    im, z, j, X, K = load(f)
    m = (
        silhouettes["visual"]
        .covered_pixels(camera_observation=observation(j, X, K))
        .astype(np.uint8)
    )
    g = np.max(
        [
            np.hypot(
                cv2.Sobel(im[..., c], cv2.CV_32F, 1, 0),
                cv2.Sobel(im[..., c], cv2.CV_32F, 0, 1),
            )
            for c in range(3)
        ],
        0,
    )
    g = np.minimum(cv2.GaussianBlur(g, (3, 3), 0), 200)
    k, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if m.mean() < 0.01:
        continue
    p = np.vstack(k)[:, 0]
    p = p[(p[:, 0] > 13) & (p[:, 0] < 626) & (p[:, 1] > 13) & (p[:, 1] < 466)]
    if len(p) < 60:
        continue
    s = {
        (dx, dy): g[p[:, 1] + dy, p[:, 0] + dx].mean()
        - 0.15 * np.hypot(dx + 5, dy + 4.5)
        for dx in range(-12, 5)
        for dy in range(-12, 5)
    }
    dx, dy = max(s, key=s.get)
    sharp = s[dx, dy]
    M = cv2.warpAffine(
        m,
        np.float32([[1, 0, dx], [0, 1, dy]]),
        (640, 480),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REPLICATE,
    )
    cv2.imwrite("work/labels/" + os.path.basename(f) + ".png", M * 255)
    n += 1
    if n % 27 == 0:
        a = im.copy()
        k, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(a, k, -1, (0, 0, 255), 1)
        cv2.putText(
            a,
            "%s %d %d %.0f" % (os.path.basename(f)[-12:], dx, dy, sharp),
            (6, 22),
            0,
            0.6,
            (0, 255, 0),
            2,
        )
        sheet.append(a)
print(n, "labelled")
w = 6
cv2.imwrite(
    "work/labels.jpg",
    cv2.resize(
        np.vstack(
            [np.hstack(sheet[i : i + w]) for i in range(0, len(sheet) // w * w, w)]
        ),
        None,
        fx=0.5,
        fy=0.5,
        interpolation=cv2.INTER_AREA,
    ),
)
