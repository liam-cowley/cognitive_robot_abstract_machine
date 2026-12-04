"""
Exceptions raised while a force/torque sensor's readings are compensated, and the
outcomes one of them carries.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from giskardpy.exceptions import SetupException
from giskardpy.middleware.ros2.exceptions import ExecutionException

# %% what a re-tare settles on


class RetareOutcome(StrEnum):
    """
    What a re-tare request settled on.
    """

    TIMED_OUT = "re-tare timed out waiting for samples"
    MOVED = "the sensor was not held still, so the bias is unchanged"
    APPLIED = "bias applied"


# %% what can go wrong


@dataclass(kw_only=True)
class WrenchCompensationUnavailable(SetupException):
    """
    Raised when nothing offers the service that re-tares a force/torque sensor.
    """

    service: str
    """
    The service that went unanswered.
    """

    def error_message(self) -> str:
        return f'No wrench compensation node offers "{self.service}".'

    def suggest_correction(self) -> str:
        return (
            "Start a wrench compensation node for this sensor, reading the topic its "
            "driver publishes."
        )


@dataclass(kw_only=True)
class ForceTorqueSensorNotTared(ExecutionException):
    """
    Raised when a force/torque sensor could not be tared before it is used.

    Pressing with an untared sensor drives the tool by whatever the reading holds
    besides contact, which is mostly the weight of what hangs past the sensor.
    """

    service: str
    """
    The re-tare service that was asked.
    """

    outcome: RetareOutcome
    """
    What the compensation node settled on instead.
    """

    def error_message(self) -> str:
        return f'Re-taring through "{self.service}" failed: {self.outcome}'

    def suggest_correction(self) -> str:
        return "Hold the sensor still and out of contact, then ask again."


@dataclass(kw_only=True)
class CompensationReadsItsOwnOutputError(SetupException):
    """
    Raised when a compensation node would publish onto the topic it reads, so every
    reading it published would be compensated again.
    """

    topic_name: str
    """
    The topic it would both read and publish.
    """

    def error_message(self) -> str:
        return f'A compensation node would read and publish "{self.topic_name}".'

    def suggest_correction(self) -> str:
        return (
            "Give the compensation a topic of its own to publish on, apart from the "
            "one the sensor's driver fills."
        )


@dataclass(kw_only=True)
class NoTransformChainInBagError(SetupException):
    """
    Raised when a recording does not connect two frames a replay has to relate.
    """

    tip: str
    """
    The frame the chain was to start at.
    """

    root: str
    """
    The frame the chain was to end at.
    """

    def error_message(self) -> str:
        return f"The recording holds no transform chain {self.tip} -> {self.root}."

    def suggest_correction(self) -> str:
        return (
            "Record /tf and /tf_static alongside the wrench, over a stretch in which "
            "both frames are published."
        )


@dataclass(kw_only=True)
class NoRestingWrenchInBagError(SetupException):
    """
    Raised when a recording holds no reading the sensor was both still and out of
    contact for, which is the only kind a load can be measured from.
    """

    readings_recorded: int
    """
    How many readings the recording holds.
    """

    def error_message(self) -> str:
        return (
            f"None of the {self.readings_recorded} readings in the recording was taken "
            f"while the sensor sat still."
        )

    def suggest_correction(self) -> str:
        return (
            "Record the sensor hanging free, held still wherever a reading is to be "
            "taken, and moved between those stops rather than throughout."
        )
