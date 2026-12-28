"""
How much of each cut-out of a person is skin, by its colour: work/skin.npy.
"""

import cv2, glob, numpy as np

s = []
for f in sorted(glob.glob("work/people/*.png")):
    q = cv2.imread(f, -1)
    m = q[..., 3] > 0
    y = cv2.cvtColor(q[..., :3], cv2.COLOR_BGR2YCrCb)
    k = (
        (y[..., 1] > 138)
        & (y[..., 1] < 178)
        & (y[..., 2] > 85)
        & (y[..., 2] < 128)
        & (y[..., 0] > 50)
    )
    s.append((k & m).sum() / m.sum())
np.save("work/skin.npy", np.array(s))
