"""
Runs the laundry basket demo on the real HSR, see :mod:`demo`.

Run it from this folder, with the HSR's Giskard, RoboKudo's doing-laundry engine and
the wrist's wrench compensation running::

    python real_hsr.py

.. note:: Importing this module needs ``tmc_control_msgs``, which drives the HSR's hand.
"""

from __future__ import annotations

from coraplex.hsrb_hand import RealHSRBPlanExecutor
from demo import main

# %% running on the real HSR

if __name__ == "__main__":
    main(executor_type=RealHSRBPlanExecutor)
