"""
Nodes that read a force-torque sensor from a ROS 2 topic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from geometry_msgs.msg import WrenchStamped

from giskardpy.motion_statechart.ros2_nodes.topics import TopicSubscriberNode
from cramph.data_types import ObservationStateValue
from cramph.node import FailsOnObservingFalse, SucceedsOnObservingTrue
from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.datastructures.wrench import Wrench

logger = logging.getLogger(__name__)

# %% reading the sensor


@dataclass(eq=False, repr=False, kw_only=True)
class ForceTorqueNode(TopicSubscriberNode[WrenchStamped]):
    """
    Superclass for all nodes that subscribe to a ROS topic that contains force and
    torque data.
    """

    msg_type: WrenchStamped = field(init=False, default=WrenchStamped)

    def force_as_np(self) -> np.ndarray:
        return np.array(
            [
                self.current_msg.wrench.force.x,
                self.current_msg.wrench.force.y,
                self.current_msg.wrench.force.z,
            ]
        )

    def force_magnitude(self) -> float:
        return float(np.linalg.norm(self.force_as_np()))

    def torque_as_np(self) -> np.ndarray:
        return np.array(
            [
                self.current_msg.wrench.torque.x,
                self.current_msg.wrench.torque.y,
                self.current_msg.wrench.torque.z,
            ]
        )

    def torque_magnitude(self) -> float:
        return float(np.linalg.norm(self.torque_as_np()))


# %% judging the force


@dataclass(eq=False, repr=False, kw_only=True)
class ForceImpactMonitor(ForceTorqueNode):
    """
    This node checks if the force magnitude is above :attr:`force_threshold`.
    """

    force_threshold: float
    """
    The force magnitude above which this monitor observes true, in newtons.
    """

    def on_tick(self) -> ObservationStateValue | None:
        """
        :return: :attr:`ObservationStateValue.UNKNOWN` until a message arrives, then
            whether the measured force exceeds :attr:`force_threshold`.
        """
        super().on_tick()
        if not self.has_msg():
            return ObservationStateValue.UNKNOWN
        if self.force_magnitude() > self.force_threshold:
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE


@dataclass(eq=False, repr=False, kw_only=True)
class AverageForceLimit(
    SucceedsOnObservingTrue, FailsOnObservingFalse, ForceTorqueNode
):
    """
    Averages the forces of the first :attr:`averaged_readings` readings that arrive
    after it started and succeeds if the magnitude of that average stays at or below
    :attr:`force_limit`, and fails otherwise, such as whether what a hand held still
    lifted weighs no more than a limit.
    """

    force_limit: float
    """
    The largest magnitude of the average force this node succeeds with, in newtons.
    """

    averaged_readings: int = 100
    """
    How many readings the force is averaged over.
    """

    _forces: list[npt.NDArray[np.float64]] = field(
        init=False, default_factory=list, repr=False
    )
    """
    The forces read since this node started.
    """

    @called_positionally
    def callback(self, msg: WrenchStamped) -> None:
        """
        :meth:`TopicSubscriberNode.callback`, keeping the force of each reading until
        :attr:`averaged_readings` are kept.
        """
        super().callback(msg)
        if len(self._forces) < self.averaged_readings:
            self._forces.append(Wrench.from_message(message=msg.wrench).force)

    def on_start(self) -> None:
        """
        :meth:`ForceTorqueNode.on_start`, forgetting the readings that arrived before.
        """
        super().on_start()
        self._forces = []

    def on_tick(self) -> ObservationStateValue | None:
        """
        :return: :attr:`ObservationStateValue.UNKNOWN` until :attr:`averaged_readings`
            arrived, then whether the magnitude of their average force stays at or below
            :attr:`force_limit`.
        """
        super().on_tick()
        forces = self._forces[: self.averaged_readings]
        if len(forces) < self.averaged_readings:
            return ObservationStateValue.UNKNOWN
        average_force = float(np.linalg.norm(np.mean(forces, axis=0)))
        logger.info(
            f"{self.name}: the force averaged over {self.averaged_readings} readings "
            f"on {self.topic_name} is {average_force:.2f} N, the limit "
            f"{self.force_limit:.2f} N."
        )
        if average_force > self.force_limit:
            return ObservationStateValue.FALSE
        return ObservationStateValue.TRUE
