"""
export.py NAME size width OUT: the trained net as one file torch reads without its
class.
"""

import sys, time, json
from network import *

name, size, width, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
n = ObstructionNet(size, width, weights=False)
try:
    n.load_state_dict(torch.load(f"work/{name}.pt"))
except Exception as e:
    print("untrained, only a test:", type(e).__name__)


class Likelihoods(nn.Module):
    def __init__(s):
        super().__init__()
        s.n = n

    def forward(s, x):
        return s.n(x.float()).sigmoid()


p = Likelihoods().eval()
x = torch.zeros(1, 4, 240, 320, dtype=torch.uint8)
torch.export.save(torch.export.export(p, (x,)), out)
from torch.export.passes import move_to_device_pass

q = move_to_device_pass(torch.export.load(out), "cuda").module()
x = torch.randint(0, 255, x.shape, dtype=torch.uint8)
p = p.cuda()
x = x.cuda()
with torch.inference_mode():
    print("largest difference", float((q(x) - p(x)).abs().max()))
    T = []
    for _ in range(200):
        torch.cuda.synchronize()
        t = time.perf_counter()
        q(x)
        torch.cuda.synchronize()
        T.append(time.perf_counter() - t)
import os

print("%.2f ms" % (1000 * sorted(T)[100]), os.path.getsize(out) / 1e6, "MB")
