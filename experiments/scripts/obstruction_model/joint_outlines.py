import sys
from posed_robot import *

os.makedirs("work/joints", exist_ok=True)
for f in sorted(glob.glob("work/labels/*.png")):
    b = os.path.basename(f)[:-4]
    im, z, j, X, K = load("work/real/" + b)
    cv2.imwrite(
        f"work/joints/{b}.png",
        silhouettes["collision"]
        .covered_pixels(camera_observation=observation(j, X, K))
        .astype(np.uint8)
        * 255,
    )
print("joints done")
