"""
What a robot states about one of its force/torque sensors, so the external contact
wrench can be recovered from what the sensor itself publishes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from semantic_digital_twin.datastructures.wrench import ForceTorqueSensorLoad

# %% turning a sensor's own reading into contact force


@dataclass(frozen=True, kw_only=True)
class WrenchCompensation:
    """
    What a node needs to turn a force/torque sensor's own reading into the external
    contact wrench, and what a caller needs to tare it.
    """

    uncompensated_topic_name: str
    """
    Topic the driver publishes the sensor's reading on, the load's weight included.
    """

    compensated_topic_name: str
    """
    Topic the external contact wrench is published on, in the sensor frame.
    """

    sensor_frame: str
    """
    The frame the sensor measures in, which its driver stamps its readings with.
    """

    gravity_frame: str
    """
    A frame of this robot whose z axis points up.

    Removing the load's weight needs the sensor's orientation against gravity, and only
    the robot knows which of its frames is level.
    """

    retare_service: str
    """
    The service that tares this sensor, measuring the constant to subtract.
    """

    load: ForceTorqueSensorLoad = field(default_factory=ForceTorqueSensorLoad)
    """
    The static load mounted past the sensor.

    Defaults to nothing mounted, so an unmeasured sensor compensates to its own reading.
    """
