"""
train.py NAME size width STEPS [w h]
"""

import sys, time, json
from network import *
from scenes import *

name, size, width, steps = (
    sys.argv[1],
    sys.argv[2],
    float(sys.argv[3]),
    int(sys.argv[4]),
)
wh = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (320, 240)
INIT = os.environ.get("INIT")
torch.backends.cudnn.benchmark = True
files_ = files()
D = torch.utils.data.DataLoader(
    Scenes(files_, steps * 32, wh),
    32,
    num_workers=20,
    pin_memory=True,
    persistent_workers=False,
    prefetch_factor=4,
)
n = ObstructionNet(size, width).cuda().to(memory_format=torch.channels_last)
INIT and n.load_state_dict(torch.load(INIT))
ema = torch.optim.swa_utils.AveragedModel(
    n, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998), use_buffers=True
)
o = torch.optim.AdamW(n.parameters(), 2e-3 if not INIT else 6e-4, weight_decay=1e-2)
sch = torch.optim.lr_scheduler.OneCycleLR(
    o, o.param_groups[0]["lr"], steps, pct_start=0.1
)
T = time.time()
A = 0


def loss(p, y):
    b = F.binary_cross_entropy_with_logits(p, y, reduction="none")
    b = b.mean() + b.flatten(2).topk(b[0, 0].numel() // 16, 2)[0].mean() * 0.5
    q = p.sigmoid()
    d = 1 - (2 * (q * y).sum((0, 2, 3)) + 1) / (q.sum((0, 2, 3)) + y.sum((0, 2, 3)) + 1)
    return b + d.mean()


for i, (x, y) in enumerate(D):
    x, y = (
        x.cuda(non_blocking=True).float().contiguous(memory_format=torch.channels_last),
        y.cuda(non_blocking=True),
    )
    with torch.autocast("cuda", torch.bfloat16):
        p = n(x)
    l = loss(p.float(), y)
    o.zero_grad(set_to_none=True)
    l.backward()
    torch.nn.utils.clip_grad_norm_(n.parameters(), 2.0)
    o.step()
    sch.step()
    ema.update_parameters(n)
    A = 0.98 * A + 0.02 * l.item() if i else l.item()
    if i % 500 == 0:
        print(i, "loss %.3f" % A, "%.0f s" % (time.time() - T), flush=True)
torch.save(ema.module.state_dict(), f"work/{name}.pt")
print("done", round(time.time() - T), "s")
