"""
Taring a force/torque sensor while a plan runs, through the re-tare service of the node
that compensates its readings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from rclpy.client import Client
from rclpy.task import Future
from std_srvs.srv import Trigger

from cramph.context import ContextExtension
from cramph.data_types import ObservationStateValue
from cramph.node import SucceedsOnObservingTrue
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from giskardpy.motion_statechart.ros_context import RosContextExtension
from giskardpy.ros2_tools.exceptions import (
    ForceTorqueSensorNotTared,
    RetareOutcome,
    WrenchCompensationUnavailable,
)
from krrood.patterns.classproperty import classproperty

# %% taring a sensor


@dataclass(eq=False, repr=False, kw_only=True)
class RetareForceTorqueSensor(SucceedsOnObservingTrue, MotionStatechartNode):
    """
    Tares a force/torque sensor through :attr:`retare_service`, so that what its
    compensation publishes afterwards is contact alone, whatever its link carries now.

    .. warning:: The sensor has to hang free and be held still until this node succeeds.
    """

    retare_service: str
    """
    The re-tare service of the node compensating the sensor, as its
    :class:`~semantic_digital_twin.robots.force_torque_sensor.WrenchCompensation` names
    it.
    """

    service_timeout: timedelta = field(default=timedelta(seconds=10))
    """
    How long to wait for :attr:`retare_service` to be offered.
    """

    _client: Client | None = field(init=False, default=None, repr=False)
    """
    The client of :attr:`retare_service`, connected during :meth:`set_up`.
    """

    _answer: Future | None = field(init=False, default=None, repr=False)
    """
    The answer to the request sent on start, once it arrives.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        :attr:`MotionStatechartNode.required_context_extensions` and the ROS access the
        service is called through.
        """
        return super().required_context_extensions + (RosContextExtension,)

    def set_up(self) -> None:
        """
        :meth:`MotionStatechartNode.set_up`, connected to :attr:`retare_service`.

        :raises WrenchCompensationUnavailable: If nothing offers :attr:`retare_service`
            within :attr:`service_timeout`.
        """
        super().set_up()
        ros_node = self.context.require_extension(
            extension_type=RosContextExtension
        ).ros_node
        self._client = ros_node.create_client(Trigger, self.retare_service)
        if not self._client.wait_for_service(
            timeout_sec=self.service_timeout.total_seconds()
        ):
            raise WrenchCompensationUnavailable(service=self.retare_service)

    def on_start(self) -> None:
        """
        :meth:`MotionStatechartNode.on_start`, asking for the re-tare.
        """
        self._answer = self._client.call_async(Trigger.Request())

    def on_tick(self) -> ObservationStateValue | None:
        """
        :meth:`MotionStatechartNode.on_tick`, observing true once the sensor was tared.

        :raises ForceTorqueSensorNotTared: If the compensation node refused to tare it.
        """
        if not self._answer.done():
            return None
        response = self._answer.result()
        if not response.success:
            raise ForceTorqueSensorNotTared(
                service=self.retare_service, outcome=RetareOutcome(response.message)
            )
        return ObservationStateValue.TRUE
