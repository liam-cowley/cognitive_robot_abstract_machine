"""
Check a force/torque sensor's declared load against a bag recorded as
``identify_wrench_compensation.py`` describes, by reporting what the load leaves of the
readings the sensor stood still for.

Usage::

    python3 validate_wrench_compensation.py BAG_DIRECTORY
"""

from __future__ import annotations

import sys

from giskardpy.ros2_tools.wrench_recording import WrenchRecording
from semantic_digital_twin.datastructures.wrench import LoadMeasurement
from semantic_digital_twin.robots.hsrb import HSRB


def main(
    bag_directory: str,
    passing_force: float = 0.6,
    passing_torque: float = 0.05,
) -> int:
    """
    Report what the declared load leaves of the recording, with no robot attached.

    .. note:: For another robot, name that robot's sensor class here.

    :param bag_directory: Directory of the recorded bag.
    :param passing_force: Force residual a correct load stays under, in N, just above
        the floor the identification of the HSRB's wrist reported.
    :param passing_torque: Torque residual it stays under, in N m, likewise.
    :return: Zero if what the compensation leaves is noise, one otherwise.
    """
    recording = WrenchRecording.from_bag(
        bag_directory=bag_directory, compensation=HSRB.wrist_wrench_compensation
    )
    readings = recording.readings_while_standing
    # The constant the sensor read in this session besides its load is what a re-tare
    # removes, so only what varies with the orientation is the load's to answer for.
    residual = LoadMeasurement.from_known_load(
        load=recording.compensation.load, readings=readings
    ).residual(readings=readings)
    print(
        f"read {recording.readings_recorded} readings, {len(readings)} of them while "
        f"standing still at {len(recording.stops)} orientations"
    )
    print(f"force  left over = {residual.force:.4f} N   (target < {passing_force})")
    print(f"torque left over = {residual.torque:.4f} N m (target < {passing_torque})")

    passed = residual.force < passing_force and residual.torque < passing_torque
    print("\nRESULT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
