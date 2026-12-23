"""
Measures what the one-minute fold cycle of `keypoint_fold_demo.py` costs with the real
HSR's controller settings, to compare :class:`fast_fold_demo.FastFoldingDemonstration`
with.

Run with DEMO=measure_baseline.py ./run.sh OUT
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import measured
import topdown
import topdown22
from fast_fold_demo import RealisticallyControlledPlanExecutor
from keypoint_fold_demo import KeypointFoldingDemonstration

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    topdown.configure(576, 432)
    topdown.decode = topdown22.decode_dark
    demo = KeypointFoldingDemonstration(
        executor_type=RealisticallyControlledPlanExecutor,
        headless=True,
        output=out,
        mode="fold",
        subdivisions=0,
        self_collision=True,
    )
    cost = measured.install(demo)
    demo.run()
    start = min(demo.log["phase_start_seconds"].values())
    summary = cost.summary(start=start, end=start + demo.log["cycle_seconds"])
    summary["waits"] = cost.waits
    (out / "cost.json").write_text(json.dumps(summary, indent=1))
    print("COST", json.dumps(summary))
