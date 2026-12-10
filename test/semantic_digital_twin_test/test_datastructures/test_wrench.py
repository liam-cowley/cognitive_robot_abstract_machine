"""
Measuring what a force/torque sensor carries from readings it took while nothing but
gravity acted on it.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from semantic_digital_twin.datastructures.wrench import (
    ForceTorqueSensorLoad,
    LoadMeasurement,
    ReadingAtRest,
    Wrench,
)
from semantic_digital_twin.exceptions import (
    SensorTurnedTooLittleToMeasureItsLoadError,
)
from semantic_digital_twin.robots.hsrb import HSRB

# %% recordings to measure from


@pytest.fixture
def carried_load() -> ForceTorqueSensorLoad:
    """
    The load the HSRB's wrist sensor carries, so a measurement is checked against one
    that was really measured rather than one invented to be recoverable.
    """
    return HSRB.wrist_wrench_compensation.load


@pytest.fixture
def read_besides_the_load() -> Wrench:
    """
    A constant of the size the HSRB's wrist sensor reads besides its load, which is two
    orders of magnitude larger than the load's own weight and has to be told from it.
    """
    return Wrench(
        force=np.array([-9.290, 12.430, -57.135]),
        torque=np.array([-0.0585, -0.0315, 0.1374]),
    )


def readings_of(
    load: ForceTorqueSensorLoad,
    bias: Wrench,
    rotations: list[np.ndarray],
    gravity: float = 9.81,
) -> list[ReadingAtRest]:
    """
    What a sensor carrying ``load`` reads while it is held still at each orientation.

    :param load: The load mounted past the sensor.
    :param bias: The constant the sensor reads besides it.
    :param rotations: Rotations from the sensor to a frame whose z axis points up.
    :param gravity: Gravitational acceleration, in m/s^2.
    """
    readings = []
    for base_R_sensor in rotations:
        gravity_in_sensor = base_R_sensor.T @ np.array([0.0, 0.0, -gravity])
        own = load.own_wrench(gravity_in_sensor=gravity_in_sensor)
        readings.append(
            ReadingAtRest(
                wrench=Wrench(
                    force=own.force + bias.force, torque=own.torque + bias.torque
                ),
                gravity_in_sensor=gravity_in_sensor,
            )
        )
    return readings


def noisy(
    readings: list[ReadingAtRest], force_noise: float, torque_noise: float
) -> list[ReadingAtRest]:
    """
    The same readings as a real sensor would have reported them.

    :param readings: What the load and the constant alone make the sensor read.
    :param force_noise: Standard deviation of the force noise, in N.
    :param torque_noise: Standard deviation of the torque noise, in N m.
    """
    noise = np.random.default_rng(0)
    return [
        ReadingAtRest(
            wrench=Wrench(
                force=reading.wrench.force + noise.normal(scale=force_noise, size=3),
                torque=reading.wrench.torque + noise.normal(scale=torque_noise, size=3),
            ),
            gravity_in_sensor=reading.gravity_in_sensor,
        )
        for reading in readings
    ]


def sweep(half_angle: float = 1.4, steps: int = 3) -> list[np.ndarray]:
    """
    Rotations turning the sensor through the range of two of its axes, as a recording
    for a load measurement has to.

    :param half_angle: How far either axis is turned each way, in rad.
    :param steps: How many orientations each axis is turned to.
    """
    return [
        Rotation.from_euler("xy", [roll, pitch]).as_matrix()
        for roll in np.linspace(-half_angle, half_angle, steps)
        for pitch in np.linspace(-half_angle, half_angle, steps)
    ]


# %% telling a load from the constant read besides it


def test_a_load_is_measured_back_out_of_the_readings_it_makes(
    carried_load, read_besides_the_load
):
    """
    The mass and first moment a load gives the readings are what is measured from them.
    """
    measured = LoadMeasurement.from_readings_at_rest(
        readings=readings_of(carried_load, read_besides_the_load, sweep())
    )

    assert measured.load.mass == pytest.approx(carried_load.mass)
    np.testing.assert_allclose(
        measured.load.first_moment, carried_load.first_moment, atol=1e-9
    )


def test_the_constant_read_besides_the_load_is_measured_with_it(
    carried_load, read_besides_the_load
):
    """
    It is what a re-tare has to find, and a measurement that folded it into the mass
    would report a load the sensor does not carry.
    """
    measured = LoadMeasurement.from_readings_at_rest(
        readings=readings_of(carried_load, read_besides_the_load, sweep())
    )

    np.testing.assert_allclose(
        measured.bias.force, read_besides_the_load.force, atol=1e-9
    )
    np.testing.assert_allclose(
        measured.bias.torque, read_besides_the_load.torque, atol=1e-9
    )


def test_what_a_measurement_leaves_over_is_the_noise_it_saw_through(
    carried_load, read_besides_the_load
):
    """
    The residual is what tells a load that still fits the sensor from one that no longer
    does, so it has to report the noise in the readings and nothing besides.
    """
    force_noise, torque_noise = 0.1, 0.01
    readings = noisy(
        readings_of(carried_load, read_besides_the_load, sweep(steps=5)),
        force_noise,
        torque_noise,
    )

    residual = LoadMeasurement.from_readings_at_rest(readings=readings).residual(
        readings=readings
    )

    assert residual.force == pytest.approx(force_noise, rel=0.3)
    assert residual.torque == pytest.approx(torque_noise, rel=0.3)


def test_the_measurement_sees_through_the_sensor_noise(
    carried_load, read_besides_the_load
):
    """
    A real recording is noisy, so the measurement has to stay near the load rather than
    fit the noise.
    """
    measured = LoadMeasurement.from_readings_at_rest(
        readings=noisy(
            readings_of(carried_load, read_besides_the_load, sweep(steps=5)), 0.1, 0.01
        )
    )

    assert measured.load.mass == pytest.approx(carried_load.mass, abs=5e-3)


# %% a load already known


def test_a_declared_load_is_left_to_answer_only_for_what_turning_changes(
    carried_load, read_besides_the_load
):
    """
    The constant a sensor reads drifts across power cycles, so a load that still
    describes the gripper leaves only noise once that constant is taken for what it is.
    """
    readings = readings_of(carried_load, read_besides_the_load, sweep())

    measurement = LoadMeasurement.from_known_load(load=carried_load, readings=readings)

    np.testing.assert_allclose(
        measurement.bias.force, read_besides_the_load.force, atol=1e-9
    )
    assert measurement.residual(readings=readings).force == pytest.approx(0.0, abs=1e-9)


def test_a_load_of_the_wrong_mass_is_not_excused_by_the_constant(
    carried_load, read_besides_the_load
):
    """
    A constant cannot absorb a wrong mass: the weight it accounts for swings with the
    orientation while the constant does not.
    """
    readings = readings_of(carried_load, read_besides_the_load, sweep())
    too_heavy = ForceTorqueSensorLoad(
        mass=carried_load.mass + 0.1, first_moment=carried_load.first_moment
    )

    residual = LoadMeasurement.from_known_load(
        load=too_heavy, readings=readings
    ).residual(readings=readings)

    assert residual.force > 0.1


# %% recordings a load cannot be measured from


def test_readings_at_one_orientation_cannot_tell_the_load_from_the_constant(
    carried_load, read_besides_the_load
):
    """
    Held still, the weight of the load and the constant are one number, and any split of
    it fits the readings exactly.
    """
    held_still = [np.eye(3)] * 10

    with pytest.raises(SensorTurnedTooLittleToMeasureItsLoadError):
        LoadMeasurement.from_readings_at_rest(
            readings=readings_of(carried_load, read_besides_the_load, held_still)
        )


def test_a_sensor_barely_turned_cannot_tell_them_apart_either(
    carried_load, read_besides_the_load
):
    """
    The orientations differ, so the measurement is solvable, but by so little that the
    sensor's noise would weigh more on the answer than its load does.
    """
    barely_turned = sweep(half_angle=np.radians(2.0))

    with pytest.raises(SensorTurnedTooLittleToMeasureItsLoadError):
        LoadMeasurement.from_readings_at_rest(
            readings=readings_of(carried_load, read_besides_the_load, barely_turned)
        )


def test_a_single_reading_measures_no_load(carried_load, read_besides_the_load):
    """
    One orientation cannot tell the load from the constant the sensor reads besides it.
    """
    with pytest.raises(SensorTurnedTooLittleToMeasureItsLoadError):
        LoadMeasurement.from_readings_at_rest(
            readings=readings_of(carried_load, read_besides_the_load, [np.eye(3)])
        )


# %% what the HSRB states about its wrist sensor


def test_the_wrist_compensation_states_everything_its_node_needs():
    """
    A node is started from the statement alone, so a name missing here is a name nothing
    can supply.
    """
    compensation = HSRB.wrist_wrench_compensation

    assert compensation.uncompensated_topic_name
    assert compensation.compensated_topic_name
    assert compensation.sensor_frame
    assert compensation.gravity_frame
    assert compensation.retare_service
    assert compensation.load.mass > 0.0


def test_the_wrist_compensation_never_publishes_onto_the_topic_it_reads():
    """
    A node whose output is its own input compensates every reading again and again, and
    hands its consumer a mix of raw and repeatedly compensated ones.
    """
    compensation = HSRB.wrist_wrench_compensation

    assert compensation.uncompensated_topic_name != compensation.compensated_topic_name
