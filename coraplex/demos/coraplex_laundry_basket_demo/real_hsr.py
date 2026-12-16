"""
Runs the laundry basket demo on the real HSR, see :mod:`demo`.

Run it from this folder, with the HSR's Giskard, the lab's Pumas navigation,
RoboKudo's doing-laundry engine and the wrist's wrench compensation running::

    python real_hsr.py
"""

from __future__ import annotations

from coraplex.plans.executors import RealRobotPlanExecutor
from demo import LaundryBasketDemonstration
from semantic_digital_twin.world_description.geometry import Scale

# %% running on the real HSR

if __name__ == "__main__":
    LaundryBasketDemonstration(
        executor_type=RealRobotPlanExecutor,
        basket_scale=Scale(0.4, 0.3, 0.22),
    ).run()
