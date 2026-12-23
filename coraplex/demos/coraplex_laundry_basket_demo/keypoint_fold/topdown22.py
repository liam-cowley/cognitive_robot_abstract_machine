"""
Trains, runs and evaluates ViTPose with the garment dataset's 22 keypoints, listed in
`NAMES`.

A keypoint a dataset does not know is left out of the loss; one a garment lacks is
trained to show no peak.
"""

from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import VitPoseForPoseEstimation

sys.path.insert(0, "/home/suturo/datasets/tshirt_keypoints_runs/final/scripts")
import topdown  # noqa: E402

K = 22
NAMES = [
    "shoulder_left",
    "neck_left",
    "neck_right",
    "shoulder_right",
    "sleeve_right_top",
    "sleeve_right_bottom",
    "armpit_right",
    "waist_right",
    "waist_left",
    "armpit_left",
    "sleeve_left_bottom",
    "sleeve_left_top",
    "neck_middle",
    "hood_top",
    "waistband_left",
    "waistband_middle",
    "waistband_right",
    "crotch",
    "hem_left_outer",
    "hem_left_inner",
    "hem_right_inner",
    "hem_right_outer",
]
topdown.FLIP = [
    3,
    2,
    1,
    0,
    11,
    10,
    9,
    8,
    7,
    6,
    5,
    4,
    12,
    13,
    16,
    15,
    14,
    17,
    21,
    20,
    19,
    18,
]
SIDES = [([0, 1, 9, 8, 10, 11], [3, 2, 6, 7, 5, 4]), ([14, 18, 19], [16, 21, 20])]
TOP, TROUSERS = list(range(14)), list(range(14, 22))


def canonical_sides(pts, vis):
    """
    Left and right as aRTF names them, for tops and trousers alike: the side named left
    lies towards the image's bottom-left.
    """
    labelled = vis > 0
    for left_set, right_set in SIDES:
        left, right = (
            [k for k in left_set if labelled[k]],
            [k for k in right_set if labelled[k]],
        )
        if left and right:
            direction = pts[left].mean(0) - pts[right].mean(0)
            if direction[1] - direction[0] >= 0:
                return pts, vis
            return pts[topdown.FLIP], vis[topdown.FLIP]
    return pts, vis


topdown.canonical_sides = canonical_sides


class GarmentCrops(topdown.ShirtCrops):
    """
    Crops with 22 keypoints; a dataset with fewer has the missing ones left out of the
    loss (weight 0).
    """

    def __init__(self, dataset: Path, split: str, train: bool) -> None:
        """
        Read a split's labels, padded to 22 keypoints.
        """
        super().__init__(dataset, split, train)
        self.labelled = np.ones(K, np.float32)
        if self.items and len(self.items[0][2]) < K:
            count = len(self.items[0][2])
            self.items = [
                (p, b, np.vstack([kp, np.zeros((K - count, 3), np.float32)]))
                for p, b, kp in self.items
            ]
            self.labelled[count:] = 0.0

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """:return: The crop, its heatmaps and which keypoints count in the loss."""
        pixels, target = super().__getitem__(index)
        return pixels, target, torch.from_numpy(self.labelled.copy())


def weighted_loss(
    heat: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """:return: Each image's mean squared heatmap error over the keypoints its dataset labels."""
    per_keypoint = ((heat - target) ** 2).mean((2, 3))
    return (per_keypoint * weight).sum(1) / weight.sum(1).clamp(min=1)


def resize_position_embeddings(model):
    """
    Fit the backbone's position embeddings to the configured input size, as
    topdown.build_model does.
    """
    old_h, old_w = model.config.backbone_config.image_size or (256, 192)
    if (old_h, old_w) == (topdown.INPUT_H, topdown.INPUT_W):
        return
    patch = model.config.backbone_config.patch_size[0]
    embeddings = model.backbone.embeddings.position_embeddings.data
    grid = (
        embeddings[:, 1:]
        .reshape(1, old_h // patch, old_w // patch, -1)
        .permute(0, 3, 1, 2)
    )
    grid = torch.nn.functional.interpolate(
        grid,
        size=(topdown.INPUT_H // patch, topdown.INPUT_W // patch),
        mode="bicubic",
        align_corners=False,
    )
    model.backbone.embeddings.position_embeddings = torch.nn.Parameter(
        torch.cat(
            [
                embeddings[:, :1],
                grid.permute(0, 2, 3, 1).reshape(1, -1, embeddings.shape[-1]),
            ],
            dim=1,
        )
    )
    for config in (model.config.backbone_config, model.backbone.config):
        config.image_size = (topdown.INPUT_H, topdown.INPUT_W)
    model.backbone.embeddings.patch_embeddings.image_size = (
        topdown.INPUT_H,
        topdown.INPUT_W,
    )


def build_model(pretrained):
    """
    A pretrained ViTPose with 22 outputs: the outputs it has are kept, hood_top starts
    as neck_back, the trousers' from the T-shirt points nearest in meaning.
    """
    model = VitPoseForPoseEstimation.from_pretrained(pretrained)
    resize_position_embeddings(model)
    old = model.head.conv
    if old.out_channels == K:
        return model
    start = {13: 12, 14: 8, 15: [7, 8], 16: 7, 17: [6, 9], 18: 10, 19: 9, 20: 6, 21: 5}
    new = torch.nn.Conv2d(old.in_channels, K, kernel_size=1)
    with torch.no_grad():
        kept = old.out_channels
        new.weight[:kept], new.bias[:kept] = old.weight, old.bias
        for k in range(kept, K):
            source = start[k] if isinstance(start[k], list) else [start[k]]
            source = [s for s in source if s < kept] or [0]
            new.weight[k], new.bias[k] = (
                old.weight[source].mean(0),
                old.bias[source].mean(0),
            )
    model.head.conv = new
    model.config.num_labels = K
    return model


def train(args: argparse.Namespace) -> None:
    """
    Train on the weighted mix of datasets, saving the best and the last model.
    """
    device = "cuda"
    model = build_model(args.pretrained).to(device)
    GarmentCrops.canonical = args.canonical_sides
    parts, weights = [], []
    for spec in args.dataset:
        path, _, share = spec.partition(":")
        part = GarmentCrops(Path(path), "train", True)
        parts.append(part)
        weights += [float(share or 1.0) / len(part)] * len(part)
    train_set = torch.utils.data.ConcatDataset(parts)
    val_set = GarmentCrops(Path(args.val_dataset), args.val_split, False)
    sampler = torch.utils.data.WeightedRandomSampler(
        weights, num_samples=args.samples_per_epoch, replacement=True
    )
    loader = DataLoader(
        train_set,
        batch_size=args.batch,
        sampler=sampler,
        num_workers=12,
        drop_last=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(val_set, batch_size=args.batch, num_workers=6)
    head = [p for n, p in model.named_parameters() if n.startswith("head")]
    backbone = [p for n, p in model.named_parameters() if not n.startswith("head")]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.lr}, {"params": head, "lr": args.lr * 10}],
        weight_decay=0.05,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[args.lr, args.lr * 10],
        total_steps=args.epochs * len(loader),
        pct_start=0.05,
    )
    scaler = torch.amp.GradScaler()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        start, total = time.time(), 0.0
        for batch in loader:
            pixels, target, weight = (t.to(device, non_blocking=True) for t in batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                heat = topdown.heatmaps(model, pixels)
            loss = weighted_loss(heat.float(), target, weight).mean() * 1000
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
        model.eval()
        val = 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for pixels, target, weight in val_loader:
                val += (
                    weighted_loss(
                        topdown.heatmaps(model, pixels.to(device)).float(),
                        target.to(device),
                        weight.to(device),
                    )
                    .mean()
                    .item()
                    * 1000
                )
        val /= len(val_loader)
        print(
            f"epoch {epoch + 1}/{args.epochs} train {total / len(loader):.4f} val {val:.4f} {time.time() - start:.0f}s",
            flush=True,
        )
        if val < best:
            best = val
            model.save_pretrained(out / "best")
        model.save_pretrained(out / "last")


class Estimator:
    """
    The crop and its mirror image through the model, averaged, as RoboKudo runs it; the
    box from the detector or given.
    """

    def __init__(
        self,
        model_path: str | Path,
        detector_path: str | Path | None = None,
        mirrored_pass: bool = True,
    ) -> None:
        """
        Load the keypoint model, and the detector if there is one.
        """
        self.model = (
            VitPoseForPoseEstimation.from_pretrained(model_path).to("cuda").eval()
        )
        self.count = self.model.config.num_labels
        self.flip = topdown.FLIP[: self.count] if self.count < K else topdown.FLIP
        self.mirrored_pass = mirrored_pass
        self.detector = None
        if detector_path:
            from ultralytics import YOLO

            self.detector = YOLO(detector_path)

    def box(self, *, path: str | Path) -> tuple[float, float, float, float] | None:
        """:return: The surest detection's x, y, width and height, or None if there is none."""
        det = self.detector.predict(str(path), verbose=False)[0]
        if not len(det.boxes):
            return None
        x0, y0, x1, y1 = det.boxes.xyxy[int(det.boxes.conf.argmax())].cpu().numpy()
        return (x0, y0, x1 - x0, y1 - y0)

    def estimate(
        self, *, image: np.ndarray, box: tuple[float, float, float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """:return: The pixel and the peak of every keypoint in the box."""
        flips = (False, True) if self.mirrored_pass else (False,)
        transforms = [topdown.crop_transform(box, flip=flip) for flip in flips]
        crops = [
            (
                (
                    (
                        cv2.warpAffine(
                            image,
                            m,
                            (topdown.INPUT_W, topdown.INPUT_H),
                            flags=cv2.INTER_LINEAR,
                        ).astype(np.float32)
                        / 255.0
                    )
                    - topdown.MEAN
                )
                / topdown.STD
            ).transpose(2, 0, 1)
            for m in transforms
        ]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            heats = (
                topdown.heatmaps(
                    self.model, torch.from_numpy(np.stack(crops)).to("cuda")
                )
                .float()
                .cpu()
                .numpy()
            )
        views = []
        for heat, m, order in zip(
            heats, transforms, (list(range(self.count)), self.flip)
        ):
            pts, peak = topdown.decode(heat)
            crop_pts = pts * np.array(
                [topdown.INPUT_W / topdown.HEAT_W, topdown.INPUT_H / topdown.HEAT_H]
            )
            inverse = cv2.invertAffineTransform(m)
            xy = np.vstack(
                [
                    (crop_pts @ inverse[:, :2].T + inverse[:, 2])[order],
                    np.zeros((K - self.count, 2)),
                ]
            )
            pk = np.concatenate([peak[order], np.zeros(K - self.count)])
            labelled = np.concatenate([np.ones(self.count), np.zeros(K - self.count)])
            canonical, _ = canonical_sides(
                xy, labelled * (pk > 0.1 if self.count == K else 1)
            )
            if not np.allclose(canonical, xy):
                xy, pk = canonical, pk[topdown.FLIP]
            views.append((xy, pk))
        apart = 0.05 * float(np.hypot(box[2], box[3]))
        xy, pk = views[0] if len(views) == 1 else combined(*views, apart=apart)
        return separate_hem_corners(xy, pk, heats, transforms, apart)


def combined(
    first: tuple[np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray],
    apart: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    :return: Two views' keypoints and peaks, averaged where the views agree to within `apart` pixels and the surer
        view's where they do not. The hem corners, whose sides the model confuses on a crumpled shirt, are then taken
        as a pair.
    """
    (xy0, pk0), (xy1, pk1) = first, second
    agree = np.linalg.norm(xy0 - xy1, axis=1) < apart
    surer = np.where((pk0 >= pk1)[:, None], xy0, xy1)
    xy = np.where(agree[:, None], (xy0 + xy1) / 2, surer)
    pk = np.where(agree, (pk0 + pk1) / 2, np.maximum(pk0, pk1))
    hem = [NAMES.index("waist_left"), NAMES.index("waist_right")]
    if agree[hem].all():
        return xy, pk
    (a0, p0), (a1, p1) = (xy0[hem], pk0[hem]), (xy1[hem], pk1[hem])
    if (
        np.linalg.norm(a0 - a1[::-1], axis=1) < apart
    ).all():  # the same two corners, named the other way round
        xy[hem], pk[hem] = (a0 + a1[::-1]) / 2, (p0 + p1[::-1]) / 2
        if p1.sum() > p0.sum():
            xy[hem], pk[hem] = xy[hem[::-1]], pk[hem[::-1]]
        return xy, pk
    # a view that gives both names to one corner loses against one that finds two
    one_corner = [np.linalg.norm(a[0] - a[1]) < apart for a in (a0, a1)]
    take_first = (
        not one_corner[0] if one_corner[0] != one_corner[1] else p0.sum() >= p1.sum()
    )
    xy[hem], pk[hem] = (a0, p0) if take_first else (a1, p1)
    return xy, pk


def separate_hem_corners(
    xy: np.ndarray,
    pk: np.ndarray,
    heats: list[np.ndarray],
    transforms: list[np.ndarray],
    apart: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    :return: The keypoints and peaks; where both hem corners lie on one, the less sure one is moved to the strongest
        hem-corner response of any view elsewhere, if there is one.
    """
    hem = [NAMES.index("waist_left"), NAMES.index("waist_right")]
    if np.linalg.norm(xy[hem[0]] - xy[hem[1]]) >= apart:
        return xy, pk
    corner = xy[hem].mean(0)
    best_peak, best_point = 0.0, None
    for heat, m in zip(heats, transforms):
        cell = np.array(
            [topdown.HEAT_W / topdown.INPUT_W, topdown.HEAT_H / topdown.INPUT_H]
        )
        at = (m[:, :2] @ corner + m[:, 2]) * cell
        ys, xs = np.mgrid[: heat.shape[1], : heat.shape[2]]
        radius = 2 * apart * float(np.hypot(*m[0, :2])) * cell[0]
        elsewhere = np.where(np.hypot(xs - at[0], ys - at[1]) < radius, 0.0, heat[hem])
        points, peaks = topdown.decode(elsewhere)
        strongest = int(peaks.argmax())
        if peaks[strongest] > best_peak:
            inverse = cv2.invertAffineTransform(m)
            best_peak, best_point = (
                float(peaks[strongest]),
                inverse[:, :2] @ (points[strongest] / cell) + inverse[:, 2],
            )
    if best_point is not None and best_peak >= 0.1:
        moved = hem[int(pk[hem].argmin())]
        xy[moved], pk[moved] = best_point, best_peak
    return xy, pk


def decode_dark(heat):
    """
    DARK (Zhang et al., CVPR 2020): the heatmap smoothed by the training Gaussian, then
    the peak of its log refined by a second-order Taylor expansion; returns (K, 2) heat
    coordinates and (K,) peak values.
    """
    k = heat.shape[0]
    pts, peaks = np.zeros((k, 2), np.float32), np.zeros(k, np.float32)
    for i in range(k):
        h = cv2.GaussianBlur(heat[i].astype(np.float32), (0, 0), 2.0)
        h = h * (heat[i].max() / max(float(h.max()), 1e-9))
        y, x = np.unravel_index(int(np.argmax(h)), h.shape)
        pts[i], peaks[i] = (x, y), heat[i][y, x]
        log = np.log(np.maximum(h, 1e-10).astype(np.float64))
        if 1 <= x < h.shape[1] - 1 and 1 <= y < h.shape[0] - 1:
            dx, dy = (
                0.5 * (log[y, x + 1] - log[y, x - 1]),
                0.5 * (log[y + 1, x] - log[y - 1, x]),
            )
            dxx = log[y, x + 1] - 2 * log[y, x] + log[y, x - 1]
            dyy = log[y + 1, x] - 2 * log[y, x] + log[y - 1, x]
            dxy = 0.25 * (
                log[y + 1, x + 1]
                - log[y + 1, x - 1]
                - log[y - 1, x + 1]
                + log[y - 1, x - 1]
            )
            hessian = np.array([[dxx, dxy], [dxy, dyy]])
            if np.linalg.det(hessian) > 1e-12 and dxx < 0:
                step = np.linalg.solve(hessian, [dx, dy])
                if np.abs(step).max() < 1.0:
                    pts[i] -= step
    return pts, peaks


def evaluate(args: argparse.Namespace) -> None:
    """
    Print how near a dataset split's labels the models find the keypoints.
    """
    if args.decoder == "dark":
        topdown.decode = decode_dark
    estimators = [
        Estimator(
            model, None if args.labelled_box else args.detector, not args.single_pass
        )
        for model in args.model.split(",")
    ]
    estimator = estimators[0]
    dataset = Path(args.dataset)
    coco = json.loads((dataset / "annotations" / f"{args.split}.json").read_text())
    annotations = {a["image_id"]: a for a in coco["annotations"]}
    per_keypoint = [[] for _ in range(K)]
    gross, images, missed = 0, 0, 0
    grasp_line = [NAMES.index(n) for n in ("waist_left", "waist_right", "neck_middle")]
    grasp_line_images, grasp_line_found = 0, 0
    for info in coco["images"][: args.limit or None]:
        path = dataset / "images" / args.split / info["file_name"]
        annotation = annotations[info["id"]]
        box = (
            tuple(annotation["bbox"]) if args.labelled_box else estimator.box(path=path)
        )
        if box is None:
            missed += 1
            continue
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        outputs = [e.estimate(image=image, box=box) for e in estimators]
        estimates = [output[0] for output in outputs]
        peaks = np.mean([output[1] for output in outputs], 0)
        counts = np.array([e.count for e in estimators])
        xy = np.zeros((K, 2))
        for k in range(K):
            having = [est[k] for est, count in zip(estimates, counts) if k < count]
            xy[k] = np.mean(having, 0) if having else 0.0
        g = np.array(annotation["keypoints"], np.float32).reshape(-1, 3)
        g = np.vstack([g, np.zeros((K - len(g), 3), np.float32)])
        pts, vis = canonical_sides(g[:, :2], g[:, 2])
        visible = (vis == 2) & (np.arange(K) < max(e.count for e in estimators))
        errors = np.linalg.norm(xy - pts, axis=1)
        for k in np.nonzero(visible)[0]:
            per_keypoint[k].append(float(errors[k]))
        images += 1
        if visible.any():
            gross += int(errors[visible].mean() / float(np.hypot(box[2], box[3])) > 0.1)
        if visible[grasp_line].all():
            grasp_line_images += 1
            grasp_line_found += int(
                (
                    (peaks[grasp_line] >= 0.1)
                    & (errors[grasp_line] / float(np.hypot(box[2], box[3])) < 0.05)
                ).all()
            )
    every = (
        np.concatenate([np.array(e) for e in per_keypoint if e])
        if any(per_keypoint)
        else np.zeros(0)
    )
    aRTF = (
        np.concatenate([np.array(e) for e in per_keypoint[:12] if e])
        if any(per_keypoint[:12])
        else np.zeros(0)
    )
    print(
        json.dumps(
            {
                "images": images,
                "missed_by_detector": missed,
                "median_error_px": float(np.median(every)) if len(every) else None,
                "mean_error_px": float(np.mean(every)) if len(every) else None,
                "median_error_px_12": float(np.median(aRTF)) if len(aRTF) else None,
                "gross_rate": gross / max(images, 1),
                "grasp_line_images": grasp_line_images,
                "grasp_line_found_rate": grasp_line_found / grasp_line_images
                if grasp_line_images
                else None,
                "visible_keypoints": int(len(every)),
                "median_error_per_keypoint_px": {
                    NAMES[k]: round(float(np.median(e)), 3)
                    for k, e in enumerate(per_keypoint)
                    if e
                },
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--dataset", required=True, action="append")
    t.add_argument("--val-dataset", required=True)
    t.add_argument("--val-split", default="val")
    t.add_argument("--pretrained", required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=6)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--samples-per-epoch", type=int, default=8000)
    t.add_argument("--canonical-sides", action="store_true")
    t.add_argument("--input", default="384x288")
    e = sub.add_parser("evaluate")
    e.add_argument("--model", required=True)
    e.add_argument(
        "--detector",
        default="/home/suturo/datasets/tshirt_keypoints_runs/final_natural/detector_yolo_pose.pt",
    )
    e.add_argument("--dataset", required=True)
    e.add_argument("--split", default="train")
    e.add_argument("--labelled-box", action="store_true")
    e.add_argument("--single-pass", action="store_true")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--decoder", choices=("quadratic", "dark"), default="quadratic")
    e.add_argument("--input", default="384x288")
    args = parser.parse_args()
    height, width = (int(v) for v in args.input.split("x"))
    topdown.configure(height, width)
    train(args) if args.command == "train" else evaluate(args)
