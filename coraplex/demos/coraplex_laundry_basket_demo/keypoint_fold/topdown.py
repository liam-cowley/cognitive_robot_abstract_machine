"""Top-down heatmap keypoints for T-shirts: train ViTPose on shirt crops, and evaluate a YOLO detector + ViTPose pipeline."""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import VitPoseConfig, VitPoseForPoseEstimation

INPUT_H, INPUT_W = 256, 192
HEAT_H, HEAT_W = 64, 48
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
FLIP = [3, 2, 1, 0, 11, 10, 9, 8, 7, 6, 5, 4]
PADDING = 1.25


def crop_transform(box, scale_jitter=1.0, shift=(0.0, 0.0), rotation=0.0, flip=False):
    """Affine from image to crop: box (x, y, w, h) expanded to the input aspect ratio and padded."""
    x, y, w, h = box
    cx, cy = x + w / 2 + shift[0] * w, y + h / 2 + shift[1] * h
    aspect = INPUT_W / INPUT_H
    if w / h > aspect:
        h = w / aspect
    else:
        w = h * aspect
    w, h = w * PADDING * scale_jitter, h * PADDING * scale_jitter
    s = INPUT_W / w
    a = math.radians(rotation)
    cos, sin = math.cos(a) * s, math.sin(a) * s
    m = np.array([[cos, sin, 0.0], [-sin, cos, 0.0]])
    m[:, 2] = np.array([INPUT_W / 2, INPUT_H / 2]) - m[:, :2] @ np.array([cx, cy])
    if flip:
        m = np.array([[-1, 0, INPUT_W - 1], [0, 1, 0]]) @ np.vstack([m, [0, 0, 1]])
    return m


def photometric(crop, rng):
    """Random brightness, contrast, hue, saturation, blur, noise and JPEG compression of an RGB float crop."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-25, 25)) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.6, 1.4), 0, 1)
    crop = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    crop = crop * rng.uniform(0.6, 1.4) + rng.uniform(-0.12, 0.12)
    mean = crop.mean()
    crop = (crop - mean) * rng.uniform(0.7, 1.3) + mean
    if rng.random() < 0.4:
        crop = cv2.GaussianBlur(crop, (0, 0), rng.uniform(0.3, 1.5))
    if rng.random() < 0.4:
        crop = crop + rng.normal(0, rng.uniform(0.005, 0.04), crop.shape)
    crop = np.clip(crop, 0, 1).astype(np.float32)
    if rng.random() < 0.4:
        ok, buffer = cv2.imencode(".jpg", (crop * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])
        crop = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
    return crop


LEFT, RIGHT = [0, 1, 9, 8, 10, 11], [3, 2, 6, 7, 5, 4]


def canonical_sides(pts, vis):
    """aRTF's convention: the side named left is the one lying towards the image's bottom-left."""
    labelled = vis > 0
    left, right = [k for k in LEFT if labelled[k]], [k for k in RIGHT if labelled[k]]
    if not left or not right:
        return pts, vis
    direction = pts[left].mean(0) - pts[right].mean(0)
    if direction[1] - direction[0] >= 0:
        return pts, vis
    return pts[FLIP], vis[FLIP]


class ShirtCrops(Dataset):
    canonical = False

    def __init__(self, dataset: Path, split: str, train: bool):
        coco = json.loads((dataset / "annotations" / f"{split}.json").read_text())
        files = {i["id"]: i["file_name"] for i in coco["images"]}
        self.items = [(dataset / "images" / split / files[a["image_id"]], a["bbox"], np.array(a["keypoints"], np.float32).reshape(-1, 3)) for a in coco["annotations"]]
        self.train = train
        ys, xs = np.mgrid[0:HEAT_H, 0:HEAT_W]
        self.grid = np.stack([xs, ys], -1).astype(np.float32)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, box, kp = self.items[index]
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        rng = np.random.default_rng() if self.train else None
        flip = bool(self.train and rng.random() < 0.5)
        m = crop_transform(
            box,
            scale_jitter=rng.uniform(0.85, 1.15) if self.train else 1.0,
            shift=tuple(rng.uniform(-0.08, 0.08, 2)) if self.train else (0.0, 0.0),
            rotation=rng.uniform(-30, 30) if self.train else 0.0,
            flip=flip,
        )
        crop = cv2.warpAffine(image, m, (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)).astype(np.float32) / 255.0
        if self.train:
            crop = photometric(crop, rng)
        pts = kp[:, :2] @ m[:, :2].T + m[:, 2]
        vis = kp[:, 2].copy()
        if flip:
            pts, vis = pts[FLIP], vis[FLIP]
        if self.canonical:
            pts, vis = canonical_sides(pts, vis)
        heat_pts = pts * np.array([HEAT_W / INPUT_W, HEAT_H / INPUT_H], np.float32)
        inside = (heat_pts[:, 0] >= 0) & (heat_pts[:, 0] < HEAT_W) & (heat_pts[:, 1] >= 0) & (heat_pts[:, 1] < HEAT_H)
        visible = (vis == 2) & inside
        d2 = ((self.grid[None] - heat_pts[:, None, None, :]) ** 2).sum(-1)
        target = np.exp(-d2 / (2 * 2.0**2)).astype(np.float32) * visible[:, None, None]
        pixels = ((crop - MEAN) / STD).transpose(2, 0, 1)
        return torch.from_numpy(pixels), torch.from_numpy(target)


def heat_loss(heat, target, mirror_agnostic):
    """Mean squared heatmap error per sample; mirror-agnostic takes the better of the target and its left/right swap."""
    loss = ((heat - target) ** 2).mean((1, 2, 3))
    if mirror_agnostic:
        loss = torch.minimum(loss, ((heat - target[:, FLIP]) ** 2).mean((1, 2, 3)))
    return loss


def heatmaps(model, pixels):
    experts = getattr(model.config.backbone_config, "num_experts", 1) or 1
    if experts > 1:
        index = torch.zeros(pixels.shape[0], dtype=torch.long, device=pixels.device)
        return model(pixel_values=pixels, dataset_index=index).heatmaps
    return model(pixel_values=pixels).heatmaps


def configure(input_h: int, input_w: int):
    global INPUT_H, INPUT_W, HEAT_H, HEAT_W
    INPUT_H, INPUT_W, HEAT_H, HEAT_W = input_h, input_w, input_h // 4, input_w // 4


def build_model(pretrained: str):
    config = VitPoseConfig.from_pretrained(pretrained)
    config.num_labels = 12
    model = VitPoseForPoseEstimation.from_pretrained(pretrained, config=config, ignore_mismatched_sizes=True)
    old_h, old_w = model.config.backbone_config.image_size or (256, 192)
    if (old_h, old_w) == (INPUT_H, INPUT_W):
        return model
    patch = model.config.backbone_config.patch_size[0]
    embeddings = model.backbone.embeddings.position_embeddings.data
    grid = embeddings[:, 1:].reshape(1, old_h // patch, old_w // patch, -1).permute(0, 3, 1, 2)
    grid = torch.nn.functional.interpolate(grid, size=(INPUT_H // patch, INPUT_W // patch), mode="bicubic", align_corners=False)
    model.backbone.embeddings.position_embeddings = torch.nn.Parameter(
        torch.cat([embeddings[:, :1], grid.permute(0, 2, 3, 1).reshape(1, -1, embeddings.shape[-1])], dim=1)
    )
    model.config.backbone_config.image_size = (INPUT_H, INPUT_W)
    model.backbone.config.image_size = (INPUT_H, INPUT_W)
    model.backbone.embeddings.patch_embeddings.image_size = (INPUT_H, INPUT_W)
    return model


def train(args):
    device = "cuda"
    model = build_model(args.pretrained).to(device)
    ShirtCrops.canonical = args.canonical_sides
    parts, weights = [], []
    for spec in args.dataset:
        path, _, share = spec.partition(":")
        for split in (args.train_splits or "train").split(","):
            part = ShirtCrops(Path(path), split, True)
            parts.append(part)
            weights += [float(share or 1.0) / len(part)] * len(part)
    train_set = torch.utils.data.ConcatDataset(parts)
    val_set = ShirtCrops(Path(args.val_dataset or args.dataset[0].partition(":")[0]), "val", False)
    sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=args.samples_per_epoch or len(train_set), replacement=True)
    loader = DataLoader(train_set, batch_size=args.batch, sampler=sampler, num_workers=12, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=args.batch, num_workers=6)
    head = [p for n, p in model.named_parameters() if n.startswith("head")]
    backbone = [p for n, p in model.named_parameters() if not n.startswith("head")]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.lr}, {"params": head, "lr": args.lr * 10}], weight_decay=0.05)
    steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[args.lr, args.lr * 10], total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        start, total = time.time(), 0.0
        for pixels, target in loader:
            pixels, target = pixels.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                heat = heatmaps(model, pixels)
            loss = heat_loss(heat.float(), target, args.mirror_agnostic).mean() * 1000
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
        model.eval()
        val = 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for pixels, target in val_loader:
                val += heat_loss(heatmaps(model, pixels.to(device)).float(), target.to(device), args.mirror_agnostic).mean().item() * 1000
        val /= len(val_loader)
        print(f"epoch {epoch + 1}/{args.epochs} train {total / len(loader):.4f} val {val:.4f} {time.time() - start:.0f}s", flush=True)
        if val < best:
            best = val
            model.save_pretrained(out / "best")
        model.save_pretrained(out / "last")


def decode(heat: np.ndarray):
    """Peak of each heatmap with sub-cell refinement by a quadratic fit; returns (K, 2) heat coords and (K,) peak values."""
    k = heat.shape[0]
    flat = heat.reshape(k, -1)
    idx = flat.argmax(1)
    ys, xs = np.divmod(idx, HEAT_W)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    for i in range(k):
        x, y = xs[i], ys[i]
        h = heat[i]
        if 0 < x < HEAT_W - 1:
            dx = 0.5 * (h[y, x + 1] - h[y, x - 1]) / max(2 * h[y, x] - h[y, x + 1] - h[y, x - 1], 1e-6)
            pts[i, 0] += np.clip(dx, -0.5, 0.5)
        if 0 < y < HEAT_H - 1:
            dy = 0.5 * (h[y + 1, x] - h[y - 1, x]) / max(2 * h[y, x] - h[y + 1, x] - h[y - 1, x], 1e-6)
            pts[i, 1] += np.clip(dy, -0.5, 0.5)
    return pts, flat.max(1)


def evaluate(args):
    from ultralytics import YOLO

    device = "cuda"
    model = VitPoseForPoseEstimation.from_pretrained(args.model).to(device).eval()
    detector = YOLO(args.detector)
    dataset = Path(args.dataset)
    coco = json.loads((dataset / "annotations" / f"{args.split}.json").read_text())
    gt = {a["image_id"]: np.array(a["keypoints"], np.float32).reshape(-1, 3) for a in coco["annotations"]}
    truth_box = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
    if args.canonical_sides:
        gt = {i: np.concatenate([canonical_sides(g[:, :2], g[:, 2])[0], canonical_sides(g[:, :2], g[:, 2])[1][:, None]], 1) for i, g in gt.items()}
    errors, found, visible_total, confident_on_unseen, confident_total = [], 0, 0, 0, 0
    per_keypoint = [[] for _ in range(12)]
    dump = []
    for image_info in coco["images"]:
        path = dataset / "images" / args.split / image_info["file_name"]
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        g = gt[image_info["id"]]
        visible = g[:, 2] == 2
        visible_total += int(visible.sum())
        if args.truth_boxes:
            box = tuple(truth_box[image_info["id"]])
        else:
            det = detector.predict(str(path), verbose=False)[0]
            if not len(det.boxes):
                continue
            x0, y0, x1, y1 = det.boxes.xyxy[int(det.boxes.conf.argmax())].cpu().numpy()
            box = (x0, y0, x1 - x0, y1 - y0)
        transforms = [crop_transform(box, flip=flip) for flip in (False, True)]
        crops = [
            (((cv2.warpAffine(image, m, (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0) - MEAN) / STD).transpose(2, 0, 1)
            for m in transforms
        ]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            heats = heatmaps(model, torch.from_numpy(np.stack(crops)).to(device)).float().cpu().numpy()
        views = []
        for heat, m, order in zip(heats, transforms, (list(range(12)), FLIP)):
            pts, peak = decode(heat)
            crop_pts = pts * np.array([INPUT_W / HEAT_W, INPUT_H / HEAT_H])
            inverse = cv2.invertAffineTransform(m)
            view_pts, view_peak = (crop_pts @ inverse[:, :2].T + inverse[:, 2])[order], peak[order]
            if args.canonical_sides:
                view_pts, view_peak = canonical_sides(view_pts, np.ones(12))[0], canonical_sides(view_pts, view_peak + 1)[1] - 1
            views.append((view_pts, view_peak))
        xy = (views[0][0] + views[1][0]) / 2
        peak = (views[0][1] + views[1][1]) / 2
        dump.append({"image_id": image_info["id"], "xy": xy.tolist(), "peak": peak.tolist()})
        confident = peak >= args.confidence
        confident_total += int(confident.sum())
        confident_on_unseen += int((confident & ~visible).sum())
        if args.mirror_agnostic:
            plain = np.linalg.norm(xy - g[:, :2], axis=1)[visible]
            swapped = np.linalg.norm(xy[FLIP] - g[:, :2], axis=1)[visible]
            if len(plain) and np.median(swapped) < np.median(plain):
                xy, peak = xy[FLIP], peak[FLIP]
                confident = peak >= args.confidence
        for k in np.nonzero(visible & confident)[0]:
            e = float(np.linalg.norm(xy[k] - g[k, :2])) * (args.scale_to_width / image_info["width"] if args.scale_to_width else 1.0)
            errors.append(e)
            per_keypoint[k].append(e)
            found += 1
    errors = np.array(errors)
    if args.dump:
        Path(args.dump).write_text(json.dumps(dump))
    print(json.dumps({
        "images": len(coco["images"]),
        "visible_keypoints": visible_total,
        "recall_visible": found / max(visible_total, 1),
        "median_error_px": float(np.median(errors)),
        "within_5px": float((errors <= 5).mean()),
        "within_10px": float((errors <= 10).mean()),
        "p95_error_px": float(np.percentile(errors, 95)),
        "confident_on_hidden_or_outside": confident_on_unseen / max(confident_total, 1),
        "median_error_per_keypoint_px": [round(float(np.median(e)), 2) if e else None for e in per_keypoint],
    }, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--dataset", required=True, action="append", help="path[:share of each epoch], repeatable")
    t.add_argument("--input-height", type=int, default=256)
    t.add_argument("--input-width", type=int, default=192)
    t.add_argument("--output", required=True)
    t.add_argument("--pretrained", default="usyd-community/vitpose-base-simple")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--train-splits", default="")
    t.add_argument("--val-dataset", default="")
    t.add_argument("--samples-per-epoch", type=int, default=0)
    t.add_argument("--mirror-agnostic", action="store_true")
    t.add_argument("--canonical-sides", action="store_true")
    e = sub.add_parser("evaluate")
    e.add_argument("--model", required=True)
    e.add_argument("--detector", required=True)
    e.add_argument("--dataset", required=True)
    e.add_argument("--input-height", type=int, default=256)
    e.add_argument("--input-width", type=int, default=192)
    e.add_argument("--split", default="test")
    e.add_argument("--confidence", type=float, default=0.3)
    e.add_argument("--truth-boxes", action="store_true")
    e.add_argument("--mirror-agnostic", action="store_true")
    e.add_argument("--canonical-sides", action="store_true")
    e.add_argument("--scale-to-width", type=float, default=0.0)
    e.add_argument("--dump", default=None)
    args = parser.parse_args()
    configure(args.input_height, args.input_width)
    train(args) if args.command == "train" else evaluate(args)
