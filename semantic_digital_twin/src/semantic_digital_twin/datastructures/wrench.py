"""
What a force/torque sensor measures, the load it carries, and how that load is measured
from readings it took while nothing but gravity acted on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from typing_extensions import TYPE_CHECKING, Self

from semantic_digital_twin.exceptions import (
    SensorTurnedTooLittleToMeasureItsLoadError,
)

if TYPE_CHECKING:
    from geometry_msgs.msg import Wrench as WrenchMessage

# %% what acts on a frame


@dataclass(kw_only=True)
class Wrench:
    """
    A force and a torque acting at one frame, laid out like ``geometry_msgs/Wrench``.
    """

    force: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    """
    The force, in N, along the axes of the frame it acts at.
    """

    torque: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    """
    The torque, in N m, about the axes of the frame it acts at.
    """

    def __sub__(self, other: Wrench) -> Wrench:
        """
        What is left of this wrench once the other one is accounted for.
        """
        return Wrench(force=self.force - other.force, torque=self.torque - other.torque)

    def rotated_into(self, *, target_R_frame: npt.NDArray[np.float64]) -> Wrench:
        """
        The same wrench read in another frame that shares the point it acts at.

        :param target_R_frame: Rotation from the frame this wrench is expressed in to
            the wanted one.
        """
        return Wrench(
            force=target_R_frame @ self.force, torque=target_R_frame @ self.torque
        )

    @classmethod
    def from_message(cls, *, message: WrenchMessage) -> Wrench:
        """
        :param message: What a driver published, in its own frame.
        """
        return cls(
            force=np.array(
                [message.force.x, message.force.y, message.force.z], dtype=float
            ),
            torque=np.array(
                [message.torque.x, message.torque.y, message.torque.z], dtype=float
            ),
        )

    def into_message(self, *, message: WrenchMessage) -> None:
        """
        Write this wrench into a message, leaving the rest of it as it is.

        :param message: The message to fill.
        """
        message.force.x, message.force.y, message.force.z = map(float, self.force)
        message.torque.x, message.torque.y, message.torque.z = map(float, self.torque)


# %% what gravity alone makes a sensor read


@dataclass(kw_only=True)
class ReadingAtRest:
    """
    What a force/torque sensor read while nothing but gravity acted on it, together with
    the direction gravity pulled in at the time.

    Several of these, taken at orientations that differ, are what the load a sensor
    carries can be measured from.
    """

    wrench: Wrench
    """
    The sensor's own reading, in the sensor frame.
    """

    gravity_in_sensor: npt.NDArray[np.float64]
    """
    Gravitational acceleration, in m/s^2, along the axes of the sensor frame.
    """


@dataclass(kw_only=True)
class WrenchResidual:
    """
    What a compensation leaves of readings it should have emptied, as the root mean
    square over every sample and axis.
    """

    force: float
    """
    The force left over, in N.
    """

    torque: float
    """
    The torque left over, in N m.
    """


# %% what a sensor carries


@dataclass(frozen=True, kw_only=True)
class ForceTorqueSensorLoad:
    """
    The static load a force/torque sensor carries, in the sensor frame: what is mounted
    past it, so the part of a reading that is its weight can be subtracted.

    The constant a sensor reads besides it drifts across power cycles, so it is tared
    per session instead of being part of the load.
    """

    mass: float = 0.0
    """
    Mass mounted past the sensor, in kg.
    """

    first_moment: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    """
    First mass moment ``mass * centre_of_mass``, in kg m.
    """

    def own_wrench(self, *, gravity_in_sensor: npt.NDArray[np.float64]) -> Wrench:
        """
        What this load alone makes the sensor read.

        :param gravity_in_sensor: Gravitational acceleration along the sensor axes.
        """
        return Wrench(
            force=self.mass * gravity_in_sensor,
            torque=np.cross(self.first_moment, gravity_in_sensor),
        )


@dataclass(kw_only=True)
class LoadMeasurement:
    """
    What readings of a resting sensor say it carries: the load, and the constant the
    sensor read besides it while they were taken.

    The two can only be told apart by turning the sensor, which swings the load's weight
    through the sensor axes while the constant stays where it is.
    """

    load: ForceTorqueSensorLoad
    """
    The load the readings are explained by.
    """

    bias: Wrench
    """
    The constant they show besides it, which is what a re-tare measures.
    """

    def residual(self, *, readings: list[ReadingAtRest]) -> WrenchResidual:
        """
        What this measurement leaves of readings only its load acted on, which is the
        noise floor a compensation using it cannot go below.

        :param readings: Readings taken while nothing touched the sensor.
        """
        left_over = [
            reading.wrench
            - self.load.own_wrench(gravity_in_sensor=reading.gravity_in_sensor)
            - self.bias
            for reading in readings
        ]
        return WrenchResidual(
            force=float(
                np.sqrt(np.mean(np.array([wrench.force for wrench in left_over]) ** 2))
            ),
            torque=float(
                np.sqrt(np.mean(np.array([wrench.torque for wrench in left_over]) ** 2))
            ),
        )

    @classmethod
    def from_known_load(
        cls, *, load: ForceTorqueSensorLoad, readings: list[ReadingAtRest]
    ) -> Self:
        """
        What a load already known leaves of the readings, as the constant that explains
        it best. Only the part that varies with the orientation is then left over, which
        is the part the load answers for.

        :param load: The load the sensor is declared to carry.
        :param readings: Readings taken while nothing touched the sensor.
        """
        left_over = [
            reading.wrench
            - load.own_wrench(gravity_in_sensor=reading.gravity_in_sensor)
            for reading in readings
        ]
        return cls(
            load=load,
            bias=Wrench(
                force=np.array([wrench.force for wrench in left_over]).mean(axis=0),
                torque=np.array([wrench.torque for wrench in left_over]).mean(axis=0),
            ),
        )

    @classmethod
    def from_readings_at_rest(
        cls,
        *,
        readings: list[ReadingAtRest],
        maximum_condition_number: float = 100.0,
    ) -> Self:
        """
        The load and constant that together best explain readings nothing but gravity
        acted on.

        :param readings: Readings taken while nothing touched the sensor, at
            orientations that differ.
        :param maximum_condition_number: How badly conditioned the measurement may be.
            Turning the sensor through the full range of two axes conditions it at about
            10, and a recording that turns it by less than roughly ten degrees passes a
            hundred, where the sensor's own noise weighs more on the result than its
            load does.
        :raises SensorTurnedTooLittleToMeasureItsLoadError: If the readings do not
            separate the load from the constant.
        """
        if len(readings) < 2:
            raise SensorTurnedTooLittleToMeasureItsLoadError(
                readings_recorded=len(readings),
                condition_number=float("inf"),
                maximum_condition_number=maximum_condition_number,
            )
        gravity = np.array([reading.gravity_in_sensor for reading in readings])
        constant_terms = np.tile(np.eye(3), (len(readings), 1))
        force_terms = np.hstack([constant_terms, gravity.reshape(-1, 1)])
        # What a unit first moment makes of the gravity pulling on it.
        moment_terms = np.vstack([-np.cross(np.eye(3), pull) for pull in gravity])
        torque_terms = np.hstack([constant_terms, moment_terms])
        for terms in (force_terms, torque_terms):
            condition_number = float(np.linalg.cond(terms))
            if condition_number > maximum_condition_number:
                raise SensorTurnedTooLittleToMeasureItsLoadError(
                    readings_recorded=len(readings),
                    condition_number=condition_number,
                    maximum_condition_number=maximum_condition_number,
                )
        measured_forces = np.array(
            [reading.wrench.force for reading in readings]
        ).reshape(-1)
        measured_torques = np.array(
            [reading.wrench.torque for reading in readings]
        ).reshape(-1)
        force_bias, mass = np.split(
            np.linalg.lstsq(force_terms, measured_forces, rcond=None)[0], [3]
        )
        torque_bias, first_moment = np.split(
            np.linalg.lstsq(torque_terms, measured_torques, rcond=None)[0], [3]
        )
        return cls(
            load=ForceTorqueSensorLoad(mass=float(mass[0]), first_moment=first_moment),
            bias=Wrench(force=force_bias, torque=torque_bias),
        )
