"""
Cut-outs of people from COCO: those large enough, with their outline.
"""

import json, cv2, numpy as np, os

R = os.path.expanduser("~/datasets/coco_val2017/")
j = json.load(open(R + "instances_val2017.json"))
cat = {c["id"]: c["name"] for c in j["categories"]}
im = {i["id"]: i for i in j["images"]}
os.makedirs("work/people", exist_ok=True)
os.makedirs("work/things", exist_ok=True)
n = {}
THINGS = {
    "bottle",
    "cup",
    "book",
    "cell phone",
    "remote",
    "scissors",
    "bowl",
    "teddy bear",
    "laptop",
    "keyboard",
    "mouse",
    "sports ball",
    "banana",
    "apple",
    "orange",
    "hair drier",
    "toothbrush",
    "handbag",
    "umbrella",
    "baseball glove",
    "tennis racket",
    "spoon",
    "fork",
    "knife",
    "clock",
    "vase",
}
for a in j["annotations"]:
    c = cat[a["category_id"]]
    if a["iscrowd"] or a["area"] < 9000 or not (c == "person" or c in THINGS):
        continue
    i = im[a["image_id"]]
    I = cv2.imread(R + "val2017/" + i["file_name"])
    m = np.zeros(I.shape[:2], np.uint8)
    cv2.fillPoly(
        m,
        [
            np.array(s).reshape(-1, 2).round().astype(np.int32)
            for s in a["segmentation"]
        ],
        255,
    )
    x, y, w, h = map(int, a["bbox"])
    x, y = max(x - 2, 0), max(y - 2, 0)
    f = "people" if c == "person" else "things"
    k = n[f] = n.get(f, 0) + 1
    cv2.imwrite(
        f"work/{f}/{k:05d}.png",
        np.dstack([I[y : y + h + 4, x : x + w + 4], m[y : y + h + 4, x : x + w + 4]]),
    )
print(n)
