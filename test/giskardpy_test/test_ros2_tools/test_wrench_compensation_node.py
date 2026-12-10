"""
Turning a raw force/torque reading into the contact wrench: removing the load, taring
the sensor, and asking a node to do so.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from std_srvs.srv import Trigger
from typing_extensions import Any

from giskardpy.ros2_tools.exceptions import (
    CompensationReadsItsOwnOutputError,
    ForceTorqueSensorNotTared,
    WrenchCompensationUnavailable,
)
from giskardpy.ros2_tools.wrench_compensation_node import (
    BiasEstimator,
    RetareOutcome,
    WrenchCompensationClient,
    WrenchCompensationNode,
    WrenchGravityCompensator,
)
from krrood_spatial_math.spatial_types import RotationMatrix
from semantic_digital_twin.datastructures.wrench import (
    ForceTorqueSensorLoad,
    Wrench,
)
from semantic_digital_twin.robots.force_torque_sensor import WrenchCompensation
from semantic_digital_twin.robots.hsrb import HSRB, HSRBService
from krrood.patterns.called_positionally import called_positionally

UPRIGHT = np.eye(3)
"""
Sensor axes aligned with the gravity frame, so gravity points along sensor -z.
"""


def rotated_about_x(angle: float) -> np.ndarray:
    """
    :param angle: How far the sensor is turned about its x axis, in rad.
    :return: The rotation from the sensor to the gravity frame.
    """
    return RotationMatrix.from_rpy(roll=angle).to_np()[:3, :3]


def reading_at_rest(load: ForceTorqueSensorLoad, base_R_sensor: np.ndarray) -> Wrench:
    """
    The raw wrench the measured load predicts when nothing touches the tool.

    :param load: The load mounted past the sensor.
    :param base_R_sensor: Rotation from the sensor to a frame whose z axis points up.
    """
    return load.own_wrench(
        gravity_in_sensor=WrenchGravityCompensator().gravity_in_sensor(
            base_R_sensor=base_R_sensor
        )
    )


@pytest.fixture
def wrist_load() -> ForceTorqueSensorLoad:
    """
    The measured wrist load, read off the robot as the bringup does.
    """
    return HSRB.wrist_wrench_compensation.load


# %% removing the load


@pytest.mark.parametrize("angle", [0.0, 0.5, np.pi / 2, np.pi, -1.3])
def test_a_resting_sensor_reports_no_contact_in_any_pose(angle, wrist_load):
    """
    The load's weight swings through the sensor axes as the wrist turns, so it has to be
    removed using the live orientation rather than a fixed offset.
    """
    load = wrist_load
    compensator = WrenchGravityCompensator(load=load)
    base_R_sensor = rotated_about_x(angle)

    contact = compensator.contact_wrench(
        raw=reading_at_rest(load, base_R_sensor), base_R_sensor=base_R_sensor
    )

    np.testing.assert_allclose(contact.force, np.zeros(3), atol=1e-9)
    np.testing.assert_allclose(contact.torque, np.zeros(3), atol=1e-9)


def test_a_push_survives_the_compensation(wrist_load):
    """
    Removing the load leaves exactly the force something pushes the sensor with.
    """
    load = wrist_load
    compensator = WrenchGravityCompensator(load=load)
    at_rest = reading_at_rest(load, UPRIGHT)
    push = np.array([0.0, 0.0, -8.0])

    contact = compensator.contact_wrench(
        raw=Wrench(force=at_rest.force + push, torque=at_rest.torque),
        base_R_sensor=UPRIGHT,
    )

    np.testing.assert_allclose(contact.force, push, atol=1e-9)


def test_an_unidentified_sensor_passes_its_reading_through():
    """
    The default load is nothing mounted, so compensation must not invent a correction.
    """
    compensator = WrenchGravityCompensator()
    reading = np.array([1.0, -2.0, 3.0])

    contact = compensator.contact_wrench(
        raw=Wrench(force=reading, torque=reading), base_R_sensor=UPRIGHT
    )

    np.testing.assert_allclose(contact.force, reading)
    np.testing.assert_allclose(contact.torque, reading)


def test_gravity_points_down_in_a_level_sensor():
    """
    In a sensor frame aligned with the gravity frame, gravity lies along its negative z
    axis.
    """
    compensator = WrenchGravityCompensator()

    np.testing.assert_allclose(
        compensator.gravity_in_sensor(base_R_sensor=UPRIGHT),
        [0.0, 0.0, -compensator.gravity],
    )


# %% re-taring


def test_a_still_sensor_yields_its_mean_residual():
    """
    Readings of a sensor held still average to the bias it reads.
    """
    estimator = BiasEstimator(required_samples=10)
    residual = np.array([0.4, -0.2, 1.1])
    generator = np.random.default_rng(0)

    for _ in range(estimator.required_samples):
        estimator.add(
            residual=Wrench(
                force=residual + generator.normal(scale=0.01, size=3), torque=residual
            )
        )

    bias = estimator.result()
    np.testing.assert_allclose(bias.force, residual, atol=0.05)
    np.testing.assert_allclose(bias.torque, residual)


def test_a_moving_sensor_is_refused():
    """
    Averaging while the arm moves would fold real motion into the bias.
    """
    estimator = BiasEstimator(required_samples=10, stationary_force_spread=0.5)

    for sample in range(estimator.required_samples):
        estimator.add(residual=Wrench(force=np.array([float(sample), 0.0, 0.0])))

    assert estimator.result() is None


def test_a_window_counts_what_it_collected():
    """
    A re-tare that ran out of time reports how far it got, which is what tells a reader
    the readings are arriving too slowly.
    """
    estimator = BiasEstimator(required_samples=4)

    assert estimator.collected == 0
    estimator.add(residual=Wrench())
    estimator.add(residual=Wrench())

    assert estimator.collected == 2

    estimator.reset()

    assert estimator.collected == 0


def test_a_window_reports_how_far_its_forces_spread():
    """
    A rejected window is only actionable if it says by how much, since the bar has to
    sit above whatever the sensor reads at rest.
    """
    estimator = BiasEstimator(required_samples=2)

    estimator.add(residual=Wrench(force=np.array([0.0, 0.0, 1.0])))
    estimator.add(residual=Wrench(force=np.array([0.0, 0.0, 3.0])))

    assert estimator.force_spread == pytest.approx(1.0)


def test_noise_averages_out_between_the_halves_of_a_window():
    """
    A reading that only jitters has to look different from one that is walking away, or
    a re-tare cannot say which stopped it.
    """
    estimator = BiasEstimator(required_samples=4)
    for force in (-1.0, 1.0, -1.0, 1.0):
        estimator.add(residual=Wrench(force=np.array([0.0, 0.0, force])))

    assert estimator.force_shift == pytest.approx(0.0)


def test_a_drifting_reading_shows_up_as_a_shift_across_the_window():
    """
    The shift is the difference between the means of the window's two halves.
    """
    estimator = BiasEstimator(required_samples=4)
    for force in (0.0, 1.0, 2.0, 3.0):
        estimator.add(residual=Wrench(force=np.array([0.0, 0.0, force])))

    # The halves average 0.5 and 2.5.
    assert estimator.force_shift == pytest.approx(2.0)


def test_a_short_window_is_not_a_result():
    """
    Fewer readings than required give no bias.
    """
    estimator = BiasEstimator(required_samples=10)

    assert not estimator.add(residual=Wrench())
    assert estimator.result() is None


def test_the_window_is_full_only_at_the_requested_count():
    """
    Adding a reading reports a full window first at the required count.
    """
    estimator = BiasEstimator(required_samples=3)

    assert [estimator.add(residual=Wrench()) for _ in range(3)] == [
        False,
        False,
        True,
    ]


def test_a_measured_bias_is_subtracted_from_later_readings():
    """
    Once tared, a reading of only the bias leaves no contact force.
    """
    drift = np.array([0.0, 0.0, 2.5])
    compensator = WrenchGravityCompensator(bias=Wrench(force=drift))

    contact = compensator.contact_wrench(raw=Wrench(force=drift), base_R_sensor=UPRIGHT)

    np.testing.assert_allclose(contact.force, np.zeros(3))


# %% the load comes from the robot


def test_the_wrist_load_is_read_from_the_robot():
    """
    The HSRB states a load with a mass and a three-dimensional first moment.
    """
    load = HSRB.wrist_wrench_compensation.load

    assert load.mass > 0.0
    assert load.first_moment.shape == (3,)


# %% asking for a re-tare

RETARE_SERVICE = HSRBService.RETARE_WRENCH


@dataclass(kw_only=True)
class ServiceAnsweringOneOutcome:
    """
    Stands in for a service client, answering every request the same way.
    """

    outcome: RetareOutcome
    """
    What the answer reports.
    """

    offered: bool = True
    """
    Whether anything offers the service at all.
    """

    calls: int = 0
    """
    How many requests were answered.
    """

    def wait_for_service(self, *, timeout_sec: float) -> bool:
        return self.offered

    @called_positionally
    def call(self, request: Trigger.Request) -> Trigger.Response:
        self.calls += 1
        response = Trigger.Response()
        response.success = self.outcome is RetareOutcome.APPLIED
        response.message = self.outcome
        return response


@dataclass(kw_only=True)
class NodeOfferingOneService:
    """
    Stands in for a ROS node, handing out one prepared service client.
    """

    client: ServiceAnsweringOneOutcome
    """
    The client every request is made through.
    """

    @called_positionally
    def create_client(self, service_type: type[Any], service_name: str):
        return self.client


def test_a_sensor_that_was_tared_needs_nothing_further():
    """
    A retare the node applied asks the service exactly once.
    """
    client = ServiceAnsweringOneOutcome(outcome=RetareOutcome.APPLIED)

    WrenchCompensationClient(
        node=NodeOfferingOneService(client=client), service=RETARE_SERVICE
    ).retare()

    assert client.calls == 1


@pytest.mark.parametrize("outcome", [RetareOutcome.MOVED, RetareOutcome.TIMED_OUT])
def test_a_refused_window_stops_the_plan_instead_of_pressing_on(outcome):
    """
    Pressing with an untared sensor drives the tool by the weight of the gripper.
    """
    client = ServiceAnsweringOneOutcome(outcome=outcome)

    with pytest.raises(ForceTorqueSensorNotTared) as raised:
        WrenchCompensationClient(
            node=NodeOfferingOneService(client=client), service=RETARE_SERVICE
        ).retare()

    assert raised.value.outcome is outcome
    assert raised.value.service == RETARE_SERVICE


def test_a_compensation_node_that_is_not_running_is_reported():
    """
    Nothing is asked of a service nobody offers; its absence is raised instead.
    """
    client = ServiceAnsweringOneOutcome(outcome=RetareOutcome.APPLIED, offered=False)

    with pytest.raises(WrenchCompensationUnavailable):
        WrenchCompensationClient(
            node=NodeOfferingOneService(client=client), service=RETARE_SERVICE
        ).retare()

    assert client.calls == 0


# %% a node that would read its own output


def test_a_node_that_would_compensate_its_own_output_is_refused(rclpy_node):
    """
    Such a node subtracts the load again from every reading it published, and hands its
    consumer a mix of raw and repeatedly compensated ones.
    """
    one_topic = WrenchCompensation(
        uncompensated_topic_name="/wrist_wrench/raw",
        compensated_topic_name="/wrist_wrench/raw",
        sensor_frame="wrist_ft_sensor_frame",
        gravity_frame="base_footprint",
        retare_service=HSRBService.RETARE_WRENCH,
    )

    with pytest.raises(CompensationReadsItsOwnOutputError):
        WrenchCompensationNode(compensation=one_topic)
