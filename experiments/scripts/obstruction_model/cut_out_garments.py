import json, os, cv2, numpy as np

H = os.path.expanduser("~/datasets/artf_clothes/full/aRTFClothes/")
for out, names in (
    (
        "garments",
        (
            "shorts-train",
            "shorts-val",
            "towels-train",
            "towels-val",
            "tshirts-train",
            "tshirts-val",
        ),
    ),
    ("garments_val", ("tshirts-test", "shorts-test")),
):
    os.makedirs("work/" + out, exist_ok=True)
    n = 0
    for q in names:
        j = json.load(open(H + q + ".json"))
        im = {i["id"]: i["file_name"] for i in j["images"]}
        for a in j["annotations"]:
            f = im[a["image_id"]]
            if out == "garments_val" and not any(
                f"location_{k}/" in f for k in (7, 8, 9)
            ):
                continue
            I = cv2.imread(H + f)
            if I is None:
                continue
            m = np.zeros(I.shape[:2], np.uint8)
            cv2.fillPoly(
                m,
                [
                    np.array(s).reshape(-1, 2).round().astype(np.int32)
                    for s in a["segmentation"]
                ],
                255,
            )
            if out == "garments":
                x, y, w, h = map(int, a["bbox"])
                I, m = (
                    I[max(y - 3, 0) : y + h + 3, max(x - 3, 0) : x + w + 3],
                    m[max(y - 3, 0) : y + h + 3, max(x - 3, 0) : x + w + 3],
                )
            s = (
                min(1, 560 / max(I.shape[:2]))
                if out == "garments"
                else 640 / I.shape[1]
            )
            cv2.imwrite(
                f"work/{out}/{n:04d}.png",
                np.dstack(
                    [
                        cv2.resize(I, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                        cv2.resize(
                            m, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST
                        ),
                    ]
                ),
            )
            n += 1
    print(out, n)
