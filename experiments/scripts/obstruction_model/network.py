import torch, torch.nn as nn, torch.nn.functional as F, torchvision


class Up(nn.Module):
    def __init__(s, i, k, o):
        super().__init__()
        s.a = nn.Sequential(
            nn.Conv2d(i + k, o, 1, bias=False),
            nn.BatchNorm2d(o),
            nn.Hardswish(),
            nn.Conv2d(o, o, 3, padding=1, groups=o, bias=False),
            nn.BatchNorm2d(o),
            nn.Conv2d(o, o, 1, bias=False),
            nn.BatchNorm2d(o),
            nn.Hardswish(),
        )

    def forward(s, x, y):
        return s.a(
            torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), y], 1)
        )


class ObstructionNet(nn.Module):
    """
    How likely each pixel shows the robot and a person; pictures come as RGB bytes.
    """

    def __init__(s, size="large", width=1.0, weights=True):
        super().__init__()
        B = torchvision.models
        f = (B.mobilenet_v3_large if size == "large" else B.mobilenet_v3_small)(
            weights="DEFAULT" if weights else None
        ).features
        s.cut = {"large": (2, 4, 7, 13), "small": (1, 2, 4, 9)}[size]
        s.f = f[: s.cut[-1]]
        c = s.f[0][0]
        k = nn.Conv2d(4, c.out_channels, 3, 2, 1, bias=False)
        with torch.no_grad():
            k.weight[:, :3] = c.weight
            k.weight[:, 3] = 0
        s.f[0][0] = k
        ch = {"large": (16, 24, 40, 112), "small": (16, 16, 24, 48)}[size]
        w = lambda c: max(8, int(c * width))
        s.register_buffer(
            "m", torch.tensor([0.485, 0.456, 0.406, 0.5]).view(1, 4, 1, 1) * 255
        )
        s.register_buffer(
            "d", torch.tensor([0.229, 0.224, 0.225, 0.5]).view(1, 4, 1, 1) * 255
        )
        s.u3, s.u2, s.u1 = (
            Up(ch[3], ch[2], w(64)),
            Up(w(64), ch[1], w(40)),
            Up(w(40), ch[0], w(24)),
        )
        s.h = nn.Conv2d(w(24), 2 * 4, 1)
        s.size = size

    def forward(s, x):
        x = (x - s.m) / s.d
        q = []
        for i, l in enumerate(s.f):
            x = l(x)
            if i + 1 in s.cut:
                q.append(x)
        x = s.u1(s.u2(s.u3(q[3], q[2]), q[1]), q[0])
        return F.pixel_shuffle(s.h(x), 2)


if __name__ == "__main__":
    for z in ("large", "small"):
        n = ObstructionNet(z, weights=False)
        x = torch.rand(1, 4, 240, 320)
        print(z, n(x).shape, sum(p.numel() for p in n.parameters()) / 1e6)
