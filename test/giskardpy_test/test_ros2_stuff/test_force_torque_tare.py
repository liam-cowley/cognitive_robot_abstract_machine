"""
Tests of taring a force/torque sensor from a statechart, through the re-tare service of
the node compensating it.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from rclpy.node import Node
from std_srvs.srv import Trigger
from typing_extensions import Iterator

from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.ros2_nodes.force_torque_tare import (
    RetareForceTorqueSensor,
)
from giskardpy.motion_statechart.ros_context import RosNodeAccess
from giskardpy.ros2_tools.exceptions import (
    ForceTorqueSensorNotTared,
    RetareOutcome,
    WrenchCompensationUnavailable,
)
from semantic_digital_twin.robots.hsrb import HSRBService
from semantic_digital_twin.world import World

# %% the service and the node asking it


@pytest.fixture
def retare_service(rclpy_node: Node, retare_outcome: RetareOutcome) -> Iterator[None]:
    """
    Offers the HSRB's re-tare service, answering every request with ``retare_outcome``,
    which each test parametrizes.
    """

    def answer(_: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        """
        :return: The retare outcome the test asks for, as the compensation node answers it.
        """
        response.success = retare_outcome is RetareOutcome.APPLIED
        response.message = retare_outcome
        return response

    service = rclpy_node.create_service(Trigger, HSRBService.RETARE_WRENCH, answer)
    yield
    rclpy_node.destroy_service(service)


def run_retare(*, rclpy_node: Node) -> RetareForceTorqueSensor:
    """
    :return: A node taring the HSRB's wrist sensor, once it succeeded.
    """
    executor = StatechartExecutor(
        context=StatechartContext(world=World()),
        extensions=[RosNodeAccess(ros_node=rclpy_node), MotionControl()],
    )
    statechart = Statechart(context=executor.context)
    retare = RetareForceTorqueSensor(
        retare_service=HSRBService.RETARE_WRENCH,
        service_timeout=timedelta(seconds=1),
    )
    statechart.add_node(node=retare)
    statechart.add_node(node=EndMotion.when_true(node=retare))
    executor.compile(statechart=statechart)
    executor.tick_until_end(timeout=5_000)
    return retare


# %% taring


@pytest.mark.parametrize("retare_outcome", [RetareOutcome.APPLIED])
def test_a_tared_sensor_lets_the_plan_go_on(rclpy_node, retare_service):
    """
    A retare the compensation node applied ends the node successfully.
    """
    retare = run_retare(rclpy_node=rclpy_node)

    assert retare.life_cycle_state is LifeCycleValue.SUCCEEDED


@pytest.mark.parametrize(
    "retare_outcome", [RetareOutcome.MOVED, RetareOutcome.TIMED_OUT]
)
def test_a_refused_retare_stops_the_plan(rclpy_node, retare_service, retare_outcome):
    """
    Weighing with an untared sensor reads whatever bias the sensor drifted to as load.
    """
    with pytest.raises(ForceTorqueSensorNotTared) as raised:
        run_retare(rclpy_node=rclpy_node)

    assert raised.value.outcome is retare_outcome
    assert raised.value.service == HSRBService.RETARE_WRENCH


def test_a_compensation_node_that_is_not_running_is_reported(rclpy_node):
    """
    Without a compensation node offering the service, the retare names the service it
    waited for.
    """
    with pytest.raises(WrenchCompensationUnavailable) as raised:
        run_retare(rclpy_node=rclpy_node)

    assert raised.value.service == HSRBService.RETARE_WRENCH
