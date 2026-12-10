"""
Tests of the statechart nodes that watch a force-torque sensor.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from geometry_msgs.msg import Vector3, Wrench, WrenchStamped
from rclpy.node import Node

from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.composites import Sequence, Parallel
from giskardpy.motion_statechart.graph_node import EndMotion
from cramph.statechart import Statechart
from giskardpy.motion_statechart.ros2_nodes.force_torque_monitor import (
    AverageForceLimit,
    ForceImpactMonitor,
)
from giskardpy.motion_statechart.ros2_nodes.topics import (
    PublishOnStart,
    WaitForMessage,
)
from semantic_digital_twin.world import World
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.ros_context import RosNodeAccess
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor

# %% an impact


def test_a_force_impact_monitor_names_its_threshold_as_a_force():
    """
    The value is the force above which the monitor fires, not a goal error.
    """
    field_names = {field.name for field in dataclasses.fields(ForceImpactMonitor)}
    assert "force_threshold" in field_names
    assert "threshold" not in field_names


def test_force_impact_node(rclpy_node):
    """
    A force impact monitor observes false while the measured force stays below its
    threshold, and true once a larger force arrives.
    """
    topic_name = "force_torque_topic"

    msg_below = WrenchStamped()

    msg_above = WrenchStamped()
    msg_above.wrench.force.x = 20.0

    statechart = Statechart(context=StatechartContext(world=World()))
    statechart.add_node(
        node=(
            parallel := Parallel(
                nodes=[
                    ForceImpactMonitor(topic_name=topic_name, force_threshold=10),
                    Sequence(
                        nodes=[
                            PublishOnStart(topic_name=topic_name, msg=msg_below),
                            WaitForMessage(
                                topic_name=topic_name, msg_type=WrenchStamped
                            ),
                            PublishOnStart(topic_name=topic_name, msg=msg_above),
                        ]
                    ),
                ]
            )
        )
    )
    statechart.add_node(node=EndMotion.when_true(node=parallel))

    json_data = statechart.to_json()
    json_str = json.dumps(json_data)
    new_json_data = json.loads(json_str)
    executor = StatechartExecutor(
        context=StatechartContext(world=World()),
        extensions=[RosNodeAccess(ros_node=rclpy_node), MotionControl()],
    )
    statechart_copy = Statechart.from_json(data=new_json_data, context=executor.context)
    executor.compile(statechart=statechart_copy)

    ft_node = statechart_copy.nodes[0].nodes[0]

    executor.tick_until_end(timeout=5_000)
    statechart_copy.draw(file_name=Path("muh.pdf"))
    assert (
        statechart_copy.state_history.get_observation_history_of_node(node=ft_node)[0]
        == ObservationStateValue.UNKNOWN
    )
    assert (
        ObservationStateValue.FALSE
        in statechart_copy.state_history.get_observation_history_of_node(node=ft_node)
    )
    assert (
        statechart_copy.state_history.get_observation_history_of_node(node=ft_node)[-1]
        == ObservationStateValue.TRUE
    )


# %% the average force against a limit


def run_average_force_limit(
    *, rclpy_node: Node, forces: list[Vector3], force_limit: float
) -> AverageForceLimit:
    """
    :return: An :class:`AverageForceLimit` over as many readings as `forces`, once it
        decided on readings of `forces` that were published after it started.
    """
    topic_name = "held_load_topic"
    executor = StatechartExecutor(
        context=StatechartContext(world=World()),
        extensions=[RosNodeAccess(ros_node=rclpy_node), MotionControl()],
    )
    statechart = Statechart(context=executor.context)
    limit = AverageForceLimit(
        topic_name=topic_name, force_limit=force_limit, averaged_readings=len(forces)
    )
    publishing = Sequence(
        nodes=[
            PublishOnStart(
                topic_name=topic_name, msg=WrenchStamped(wrench=Wrench(force=force))
            )
            for force in forces
        ]
    )
    statechart.add_node(node=limit)
    statechart.add_node(node=publishing)
    publishing.start_condition = limit.is_running
    statechart.add_node(node=EndMotion.when_true(node=limit))
    statechart.add_node(node=EndMotion.when_failed(node=limit))
    executor.compile(statechart=statechart)

    executor.tick_until_end(timeout=5_000)

    return limit


@pytest.mark.parametrize(
    "held_force, expected_outcome",
    [
        (Vector3(z=-1.5), LifeCycleValue.SUCCEEDED),
        (Vector3(z=-4.0), LifeCycleValue.FAILED),
    ],
    ids=["within_the_limit", "beyond_the_limit"],
)
def test_the_average_force_is_held_against_its_limit(
    rclpy_node, held_force, expected_outcome
):
    """
    The node succeeds while the averaged force stays within its limit and fails beyond
    it.
    """
    limit = run_average_force_limit(
        rclpy_node=rclpy_node, forces=[held_force, held_force], force_limit=2.5
    )

    assert limit.life_cycle_state is expected_outcome


def test_a_swinging_load_is_weighed_by_its_average_force(rclpy_node):
    """
    A load swinging to and fro pulls sideways in turn, which cancels out on average,
    though every single reading is larger than the limit.
    """
    limit = run_average_force_limit(
        rclpy_node=rclpy_node,
        forces=[Vector3(x=3.0, z=-1.5), Vector3(x=-3.0, z=-1.5)],
        force_limit=2.5,
    )

    assert limit.life_cycle_state is LifeCycleValue.SUCCEEDED
