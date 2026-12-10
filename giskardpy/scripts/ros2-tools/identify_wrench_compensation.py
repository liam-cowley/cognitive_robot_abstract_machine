"""
Measure the load a force/torque sensor carries from a recorded bag, and print it as the
annotation a robot declares it in. The residual it reports is that sensor's noise floor:
what a correct compensation still leaves.

How to record the bag and measure from it, with nothing of this workspace running::

    ros2 bag record -s mcap -o wrist_load /wrist_wrench/raw /tf /tf_static
    # Take the gripper off whatever it holds, then move the wrist through the range of
    # two of its axes, stopping about a second at each of ten to twenty orientations,
    # with nothing touching it.
    python3 identify_wrench_compensation.py wrist_load
"""

from __future__ import annotations

import sys

import numpy as np

from giskardpy.ros2_tools.wrench_recording import WrenchRecording
from semantic_digital_twin.datastructures.wrench import LoadMeasurement
from semantic_digital_twin.robots.hsrb import HSRB


def main(bag_directory: str) -> None:
    """
    Print the load the recording says the sensor carries, and what it leaves over.

    .. note:: For another robot, name that robot's sensor class here.

    :param bag_directory: Directory of the recorded bag.
    """
    recording = WrenchRecording.from_bag(
        bag_directory=bag_directory, compensation=HSRB.wrist_wrench_compensation
    )
    readings = recording.readings_at_each_stop
    print(
        f"read {recording.readings_recorded} readings, standing still at "
        f"{len(readings)} orientations"
    )

    measurement = LoadMeasurement.from_readings_at_rest(readings=readings)
    load = measurement.load
    residual = measurement.residual(readings=recording.readings_while_standing)
    print(
        f"\nload=ForceTorqueSensorLoad(\n"
        f"    mass={load.mass:.4f},\n"
        f"    first_moment=np.array("
        f"[{', '.join(f'{term:.4f}' for term in load.first_moment)}]),\n"
        f"),\n"
    )
    print(
        f"what it leaves of the recording: {residual.force:.4f} N and "
        f"{residual.torque:.4f} N m"
    )
    print(
        "the constant it read besides the load, which a re-tare measures per session: "
        f"{np.round(measurement.bias.force, 3)} N, "
        f"{np.round(measurement.bias.torque, 4)} N m"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
