#!/usr/bin/env python3
"""
A recorded bag of a force/torque sensor's raw readings, replayed into the readings its
load can be measured from and its compensation checked against.

The bag has to hold the sensor's uncompensated topic together with ``/tf`` and
``/tf_static``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum

import numpy as np
import numpy.typing as npt
import rosbag2_py
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped, WrenchStamped
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from typing_extensions import Self

from giskardpy.ros2_tools.exceptions import (
    NoRestingWrenchInBagError,
    NoTransformChainInBagError,
)
from giskardpy.ros2_tools.wrench_compensation_node import WrenchGravityCompensator
from krrood_spatial_math.spatial_types import Quaternion
from semantic_digital_twin.datastructures.wrench import ReadingAtRest, Wrench
from semantic_digital_twin.robots.force_torque_sensor import WrenchCompensation


# %% what a bag holds


class TransformTopic(StrEnum):
    """
    The topics the transform chain is rebuilt from.
    """

    MOVING = "/tf"
    STATIC = "/tf_static"


@dataclass(frozen=True, kw_only=True)
class RecordedSample:
    """
    Something a bag holds, and when it was recorded.
    """

    time: float
    """
    When it was recorded, in seconds.
    """

    @staticmethod
    def seconds_of(*, stamp: Time) -> float:
        """
        :param stamp: The stamp a recorded message carries.
        :return: The same moment in seconds.
        """
        return stamp.sec + stamp.nanosec * 1e-9


@dataclass(frozen=True, kw_only=True)
class SampledRotation(RecordedSample):
    """
    One recorded transform, reduced to the rotation a wrench has to be turned by.
    """

    rotation: npt.NDArray[np.float64]
    """
    Rotation from the child frame to the parent frame, as a 3x3 matrix.
    """

    @classmethod
    def from_message(cls, *, transform: TransformStamped) -> Self:
        """
        :param transform: One transform of a recorded transform message.
        """
        rotation = transform.transform.rotation
        return cls(
            time=cls.seconds_of(stamp=transform.header.stamp),
            rotation=Quaternion(
                x=rotation.x, y=rotation.y, z=rotation.z, w=rotation.w
            ).rotation_matrix.to_np()[:3, :3],
        )


@dataclass(frozen=True, kw_only=True)
class StampedWrench(RecordedSample):
    """
    One recorded reading of the sensor.
    """

    wrench: Wrench
    """
    The reading itself, in the sensor frame.
    """

    @classmethod
    def from_message(cls, *, message: WrenchStamped) -> Self:
        """
        :param message: One recorded reading, as its driver published it.
        """
        return cls(
            time=cls.seconds_of(stamp=message.header.stamp),
            wrench=Wrench.from_message(message=message.wrench),
        )


@dataclass(frozen=True, kw_only=True)
class TransformKey:
    """
    The two frames one recorded transform relates.
    """

    parent: str
    """
    The frame the transform is expressed in.
    """

    child: str
    """
    The frame it places.
    """

    @classmethod
    def from_message(cls, *, transform: TransformStamped) -> Self:
        """
        :param transform: One transform of a recorded transform message.
        """
        return cls(parent=transform.header.frame_id, child=transform.child_frame_id)


@dataclass(kw_only=True)
class RecordedTransforms:
    """
    The transforms a bag holds, kept apart by whether they can change.
    """

    moving: dict[TransformKey, list[SampledRotation]] = field(default_factory=dict)
    """
    Rotations over time, per parent and child frame, in the order they were recorded.
    """

    static: dict[TransformKey, npt.NDArray[np.float64]] = field(default_factory=dict)
    """
    Rotations that hold for the whole recording, per parent and child frame.
    """

    def add(self, *, topic: str, transform: TransformStamped) -> None:
        """
        :param topic: The transform topic the message arrived on.
        :param transform: One transform of that message.
        """
        sample = SampledRotation.from_message(transform=transform)
        if topic == TransformTopic.STATIC:
            self.static[TransformKey.from_message(transform=transform)] = (
                sample.rotation
            )
            return
        self.moving.setdefault(
            TransformKey.from_message(transform=transform), []
        ).append(sample)

    def sort(self) -> None:
        """
        Put every recorded series in the order it was recorded in, so a rotation can be
        looked up by time.
        """
        for series in self.moving.values():
            series.sort(key=lambda sample: sample.time)

    def chain(self, *, tip: str, root: str) -> list[str]:
        """
        :param tip: The frame to start at.
        :param root: The frame to end at.
        :return: The frames from ``tip`` up to ``root``.
        :raises NoTransformChainInBagError: If the recording does not connect the two.
        """
        parent = {key.child: key.parent for key in (*self.static, *self.moving)}
        path, current = [tip], tip
        while current != root:
            if current not in parent:
                raise NoTransformChainInBagError(tip=tip, root=root)
            current = parent[current]
            path.append(current)
        return path

    def rotation_along(
        self, *, path: list[str], time: float
    ) -> npt.NDArray[np.float64]:
        """
        :param path: The frames from the tip up to the root, as :meth:`chain` returns.
        :param time: When the rotation is wanted, in seconds.
        :return: The rotation from the first frame of the path to the last, at the
            recorded sample nearest that time.
        """
        rotation = np.eye(3)
        for child, parent in zip(path[:-1], path[1:]):
            key = TransformKey(parent=parent, child=child)
            if key in self.static:
                edge = self.static[key]
            else:
                series = self.moving[key]
                times = np.array([sample.time for sample in series])
                edge = series[int(np.argmin(np.abs(times - time)))].rotation
            rotation = edge @ rotation
        return rotation


# %% where the sensor stood still


@dataclass(kw_only=True)
class Stop:
    """
    The readings taken while the sensor stood at one orientation.
    """

    readings: list[ReadingAtRest] = field(default_factory=list)
    """
    The readings themselves, in the order they were taken.
    """

    times: list[float] = field(default_factory=list)
    """
    When each of them was taken, in seconds.
    """

    @property
    def duration(self) -> timedelta:
        """
        How long the sensor stood here.
        """
        return timedelta(seconds=self.times[-1] - self.times[0])

    def holds(self, *, reading: ReadingAtRest, alignment: float) -> bool:
        """
        :param reading: A reading taken after the ones collected here.
        :param alignment: Smallest cosine between two gravity directions that still
            counts as the same orientation.
        :return: Whether the sensor was still standing here when it was taken.
        """
        standing = self.readings[0].gravity_in_sensor
        pull = reading.gravity_in_sensor
        turned_by = float(np.dot(standing, pull)) / float(
            np.linalg.norm(standing) * np.linalg.norm(pull)
        )
        return turned_by >= alignment

    def averaged(self) -> ReadingAtRest:
        """
        The whole stop as one reading, which is the sensor's own noise averaged out of
        it.
        """
        return ReadingAtRest(
            wrench=Wrench(
                force=np.array(
                    [reading.wrench.force for reading in self.readings]
                ).mean(axis=0),
                torque=np.array(
                    [reading.wrench.torque for reading in self.readings]
                ).mean(axis=0),
            ),
            gravity_in_sensor=np.array(
                [reading.gravity_in_sensor for reading in self.readings]
            ).mean(axis=0),
        )


# %% a replayed recording


@dataclass(kw_only=True)
class WrenchRecording:
    """
    What one sensor's bag holds, as the orientations it was held still at.
    """

    compensation: WrenchCompensation
    """
    What the sensor states, whose topics and frames the recording was read with.
    """

    stops: list[Stop]
    """
    The orientations the sensor was held still at, in the order it was held at them.
    """

    readings_recorded: int
    """
    How many readings the bag held, whether the sensor stood still for them or not.
    """

    @classmethod
    def from_bag(
        cls,
        *,
        bag_directory: str,
        compensation: WrenchCompensation,
        settled_gravity_alignment: float = 0.9995,
        minimum_stop: timedelta = timedelta(milliseconds=200),
    ) -> Self:
        """
        :param bag_directory: Directory of the recorded bag.
        :param compensation: What the sensor whose readings to read states.
        :param settled_gravity_alignment: Cosine between two gravity directions below
            which the sensor counts as having been turned away; two degrees by default,
            which is wider than the jitter of a still wrist and narrower than the steps
            of a sweep through it.
        :param minimum_stop: How long the sensor has to stand at an orientation for its
            readings there to count, long enough that a sweep passing through an
            orientation is not taken for a stop at it.
        :raises NoRestingWrenchInBagError: If the sensor stood still nowhere in the bag.
        :raises NoTransformChainInBagError: If the recording cannot place the sensor
            against the gravity frame.
        """
        compensator = WrenchGravityCompensator(load=compensation.load)
        wrenches, transforms = cls._read_bag(
            bag_directory=bag_directory, compensation=compensation
        )
        transforms.sort()
        path = transforms.chain(
            tip=compensation.sensor_frame, root=compensation.gravity_frame
        )
        stops: list[Stop] = []
        for sample in wrenches:
            reading = compensator.at_rest(
                raw=sample.wrench,
                base_R_sensor=transforms.rotation_along(path=path, time=sample.time),
            )
            if not stops or not stops[-1].holds(
                reading=reading, alignment=settled_gravity_alignment
            ):
                stops.append(Stop())
            stops[-1].readings.append(reading)
            stops[-1].times.append(sample.time)
        standing = [stop for stop in stops if stop.duration >= minimum_stop]
        if not standing:
            raise NoRestingWrenchInBagError(readings_recorded=len(wrenches))
        return cls(
            compensation=compensation,
            stops=standing,
            readings_recorded=len(wrenches),
        )

    @staticmethod
    def _read_bag(
        *, bag_directory: str, compensation: WrenchCompensation
    ) -> tuple[list[StampedWrench], RecordedTransforms]:
        """
        :param bag_directory: Directory of the recorded bag.
        :param compensation: What names the uncompensated topic to read.
        :return: The readings in the order they were taken, and the transforms recorded
            alongside them.
        """
        reader = rosbag2_py.SequentialReader()
        reader.open(
            rosbag2_py.StorageOptions(uri=bag_directory, storage_id="mcap"),
            rosbag2_py.ConverterOptions("", ""),
        )
        message_type = {
            topic.name: get_message(topic.type)
            for topic in reader.get_all_topics_and_types()
        }

        wrenches: list[StampedWrench] = []
        transforms = RecordedTransforms()
        while reader.has_next():
            topic, data, _ = reader.read_next()
            message = deserialize_message(data, message_type[topic])
            if topic == compensation.uncompensated_topic_name:
                wrenches.append(StampedWrench.from_message(message=message))
            elif topic in tuple(TransformTopic):
                for transform in message.transforms:
                    transforms.add(topic=topic, transform=transform)
        wrenches.sort(key=lambda sample: sample.time)
        return wrenches, transforms

    @property
    def readings_while_standing(self) -> list[ReadingAtRest]:
        """
        Every reading the sensor stood still for, which is where a compensation's noise
        floor shows.
        """
        return [reading for stop in self.stops for reading in stop.readings]

    @property
    def readings_at_each_stop(self) -> list[ReadingAtRest]:
        """
        One reading per orientation the sensor was held at, which is what its load is
        measured from: a long stop says no more about the load than a short one, and
        averaging a stop leaves the sensor's noise out of the measurement.
        """
        return [stop.averaged() for stop in self.stops]
