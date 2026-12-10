"""
Run the wrench compensation for the HSRB's wrist sensor, and tare it with the arm
hanging free and held still::

    python3 hsrb_wrench_compensation.py
    ros2 service call /wrist_wrench/retare std_srvs/srv/Trigger
"""

from __future__ import annotations

import rclpy
from rclpy.executors import MultiThreadedExecutor

from giskardpy.ros2_tools.wrench_compensation_node import WrenchCompensationNode
from semantic_digital_twin.robots.hsrb import HSRB


def main() -> None:
    """
    Compensate the wrist sensor until the process is stopped, reading the raw topic the
    robot's own driver publishes and the transforms its state publisher does.

    .. note:: Spun by more than one thread on purpose: a re-tare blocks on its window
        of readings, which the subscription has to keep delivering meanwhile.
    """
    rclpy.init()
    node = WrenchCompensationNode(compensation=HSRB.wrist_wrench_compensation)
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    executor.spin()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
