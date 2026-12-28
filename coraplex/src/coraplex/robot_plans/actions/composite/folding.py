"""
Actions that fold a T-shirt lying spread out, each in stages of grasping points of the
shirt and laying them down elsewhere, worked out from where its landmarks lie.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from typing_extensions import Self

from coraplex.robot_plans.actions.base import SequentialAction
from coraplex.robot_plans.mixins import (
    HasArmParameter,
    HasVariablePoses,
    MovesToolCenterPoint,
    OperatesGripper,
)
from cramph.composites import Parallel
from cramph.node import StatechartNode
from cramph.world_access import WorldAccess
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from krrood.patterns.classproperty import classproperty
from krrood.patterns.field_metadata import JSONMetadata
from krrood.patterns.mixin import ParameterMixin
from krrood_spatial_math.spatial_types import (
    Point3Dimensional,
    Pose3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)
from semantic_digital_twin.collision_checking.collision_matrix import CollisionRule
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionForEndEffector,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    TShirt,
    TShirtLandmark,
)

# %% points of a T-shirt


@dataclass(kw_only=True, frozen=True)
class GarmentPoint:
    """
    A point of a T-shirt midway between landmarks, or a landmark itself when it is given
    by one.
    """

    landmarks: tuple[TShirtLandmark, ...]
    """
    The landmarks the point lies midway between.
    """

    @classmethod
    def from_landmark(cls, *, landmark: TShirtLandmark) -> Self:
        """
        :param landmark: A landmark.
        :return: The point at the landmark.
        """
        return cls(landmarks=(landmark,))

    @classproperty
    def neck_middle(cls) -> GarmentPoint:
        """
        The middle of the neck hole, between the collar points.
        """
        return cls(landmarks=(TShirtLandmark.LEFT_COLLAR, TShirtLandmark.RIGHT_COLLAR))

    @classproperty
    def hem_middle(cls) -> GarmentPoint:
        """
        The middle of the hem, between the hem corners.
        """
        return cls(landmarks=(TShirtLandmark.LEFT_HEM, TShirtLandmark.RIGHT_HEM))

    def world_position(self, *, t_shirt: TShirt) -> Point3Dimensional:
        """
        :param t_shirt: The T-shirt the point lies on.
        :return: Where the point lies now, in the world's root frame.
        :raises LandmarkPositionUnknown: If the position of one of the landmarks the
            point lies between is not known.
        """
        world = t_shirt._world
        positions = [
            world.transform(
                spatial_object=t_shirt.landmark_position(landmark=landmark).position,
                target_frame=world.root,
            ).to_np()[:3]
            for landmark in self.landmarks
        ]
        return Point3Dimensional.from_iterable(
            data=np.mean(positions, axis=0), reference_frame=world.root
        )


# %% where a grasped point is laid


@dataclass(kw_only=True, frozen=True)
class Placement(ABC):
    """
    Where a fold move lays the point it grasped, worked out from where the landmarks of
    the T-shirt lie when the move begins.
    """

    @abstractmethod
    def target(
        self, *, t_shirt: TShirt, grasped: Point3Dimensional
    ) -> Point3Dimensional:
        """
        :param t_shirt: The T-shirt being folded.
        :param grasped: Where the grasped point lies, in the world's root frame.
        :return: Where the move lays the grasped point, in the world's root frame.
        :raises LandmarkPositionUnknown: If the position of a landmark the placement
            depends on is not known.
        """


@dataclass(kw_only=True, frozen=True)
class OntoPoint(Placement):
    """
    Lays the grasped point onto another point of the T-shirt.
    """

    point: GarmentPoint
    """
    The point the grasped point is laid onto.
    """

    def target(
        self, *, t_shirt: TShirt, grasped: Point3Dimensional
    ) -> Point3Dimensional:
        return self.point.world_position(t_shirt=t_shirt)


@dataclass(kw_only=True, frozen=True)
class AcrossLine(Placement):
    """
    Lays the grasped point where folding the T-shirt over the line through two of its
    points takes it: half a turn about the line.
    """

    start: GarmentPoint
    """
    One point of the fold line.
    """

    end: GarmentPoint
    """
    The other point of the fold line.
    """

    def target(
        self, *, t_shirt: TShirt, grasped: Point3Dimensional
    ) -> Point3Dimensional:
        start = self.start.world_position(t_shirt=t_shirt)
        end = self.end.world_position(t_shirt=t_shirt)
        nearest, _ = grasped.project_to_line(
            line_point=start, line_direction=end - start
        )
        return nearest + (nearest - grasped)


# %% stages of a folding


@dataclass(kw_only=True, frozen=True)
class FoldMove:
    """
    One gripper's part of a fold stage: grasping a point of the T-shirt and laying it
    down elsewhere.
    """

    grasped: GarmentPoint
    """
    The point the gripper grasps.
    """

    placement: Placement
    """
    Where the gripper lays the grasped point.
    """

    def target(self, *, t_shirt: TShirt) -> Point3Dimensional:
        """
        :param t_shirt: The T-shirt being folded, its landmarks where they lie before
            the move.
        :return: Where the move lays the grasped point, in the world's root frame.
        :raises LandmarkPositionUnknown: If the position of a landmark the move depends
            on is not known.
        """
        return self.placement.target(
            t_shirt=t_shirt, grasped=self.grasped.world_position(t_shirt=t_shirt)
        )


@dataclass(kw_only=True, frozen=True)
class FoldStage:
    """
    The moves made at once, one per gripper, as in the stages of a FoldNet folding
    demonstration (Chen et al., *FoldNet*, RA-L 2026).
    """

    moves: tuple[FoldMove, ...]
    """
    The moves, each worked out from where the landmarks lie when the stage begins.
    """

    @classmethod
    def from_landmarks(
        cls, *, landmarks: tuple[TShirtLandmark, ...], placement: Placement
    ) -> Self:
        """
        :param landmarks: The landmarks to grasp, one per gripper.
        :param placement: Where each of them is laid.
        :return: The stage laying each landmark as the placement says.
        """
        return cls(
            moves=tuple(
                FoldMove(
                    grasped=GarmentPoint.from_landmark(landmark=landmark),
                    placement=placement,
                )
                for landmark in landmarks
            )
        )


# %% how the hand carries the cloth


@dataclass(kw_only=True)
class FoldingMotion:
    """
    How a hand pinches a cloth lying on a surface and carries it over an arc to where it
    lays it down: a half circle, or a flatter arc where that would rise too high.
    """

    approach_height: float = 0.1
    """
    How far above the cloth the hand comes before it lowers onto it and after it let go,
    in metres.
    """

    pinch_height: float = 0.015
    """
    How far above the cloth the fingers meet when they pinch it or lay it down, in
    metres.
    """

    pinch_pitch: float = math.radians(60)
    """
    How steeply the hand points down, tilted away from the robot's base, in radians.
    """

    lift_height: float = 0.04
    """
    How far the pinched cloth is lifted straight up before it is carried over, in
    metres.
    """

    maximum_arc_height: float = 0.25
    """
    How far the arc rises above where it starts at most, in metres, so a robot reaches
    its top with the hand pointing down.
    """

    waypoint_count: int = 8
    """
    Into how many straight moves the arc is split.
    """

    waypoint_tolerance: float = 0.04
    """
    How near the hand passes the waypoints of the arc, in metres.
    """

    carrying_velocity: float = 0.12
    """
    How fast the hand carries the cloth, in metres per second: slowly enough that the
    lifted part lies down instead of bunching up.
    """


@dataclass(kw_only=True)
class FoldPath:
    """
    The tool frame goals that pinch a point of a cloth, carry it over and lay it down.
    """

    approach: Pose3Dimensional
    """
    Above the point to pinch.
    """

    pinch: Pose3Dimensional
    """
    Where the fingers close on the cloth.
    """

    carry: list[Pose3Dimensional]
    """
    The waypoints of the arc from straight above the pinch to straight above the
    release.
    """

    release: Pose3Dimensional
    """
    Where the fingers let go of the cloth.
    """

    retreat: Pose3Dimensional
    """
    Above the point the cloth was laid on.
    """

    @property
    def poses(self) -> list[Pose3Dimensional]:
        """
        :return: Every goal of the path, in the order they are reached.
        """
        return [self.approach, self.pinch, *self.carry, self.release, self.retreat]


# %% folding actions


@dataclass(kw_only=True, eq=False)
class HasFoldingParameters(HasArmParameter, ParameterMixin):
    """
    Mixin for actions that fold a T-shirt lying spread out with one arm.
    """

    t_shirt: TShirt
    """
    The T-shirt to fold.
    """

    motion: FoldingMotion = field(default_factory=FoldingMotion)
    """
    How the hand carries the cloth.
    """


@dataclass(eq=False, repr=False, kw_only=True)
class FoldStageAction(
    MovesToolCenterPoint,
    OperatesGripper,
    HasVariablePoses,
    SequentialAction,
    HasFoldingParameters,
):
    """
    Makes the moves of a stage of a folding one after another: pinches a point of
    :attr:`t_shirt`, carries it over an arc and lays it down.

    The landmarks of the T-shirt are read when the stage starts, not when it is planned.
    """

    stage: FoldStage
    """
    The stage to make.
    """

    position_threshold: float = 0.015
    """
    Looser than that of other tool center point moves, since cloth is pinched with room
    to spare.
    """

    _paths: list[FoldPath] = field(
        default_factory=list,
        init=False,
        repr=False,
        metadata=JSONMetadata(serialize=True).as_dict(),
    )
    """
    The path of each move, set when this stage starts.

    Sent along with the stage, because a receiver does not expand it again.
    """

    def create_temporary_collision_rules(self) -> list[CollisionRule]:
        """
        :return: An allowance for the gripper to touch the cloth and what it lies on.
        """
        return [AllowCollisionForEndEffector(end_effector=self.arm.end_effector)]

    def create_steps(self) -> list[StatechartNode]:
        self._paths = [
            self._variable_path(name=f"move {index}")
            for index in range(len(self.stage.moves))
        ]
        return [step for path in self._paths for step in self._steps_along(path=path)]

    def _variable_path(self, *, name: str) -> FoldPath:
        """
        :param name: Names the path, unique among those of this stage.
        :return: A new path whose goals are set when this stage starts.
        """

        def variable_pose(goal: str) -> Pose3Dimensional:
            """
            :param goal: Names the goal, unique among those of the path.
            :return: A new goal set when the stage starts.
            """
            return self.create_variable_pose(
                name=f"{name}/{goal}", reference_frame=self.world.root
            )

        return FoldPath(
            approach=variable_pose("approach"),
            pinch=variable_pose("pinch"),
            carry=[
                variable_pose(f"carry {index}")
                for index in range(self.motion.waypoint_count + 1)
            ],
            release=variable_pose("release"),
            retreat=variable_pose("retreat"),
        )

    def _steps_along(self, *, path: FoldPath) -> list[StatechartNode]:
        """
        :param path: The path of a move.
        :return: The steps making the move.
        """
        return [
            self._move_fingers_at(target=path.approach, state_type=GripperState.OPEN),
            self.tool_center_point_goal(target=path.pinch, arm=self.arm),
            self._move_fingers_at(target=path.pinch, state_type=GripperState.CLOSE),
            *(self._carrying_goal(target=target) for target in path.carry),
            self.tool_center_point_goal(
                target=path.release,
                arm=self.arm,
                cruise_linear_velocity=self.motion.carrying_velocity,
            ),
            self._move_fingers_at(target=path.release, state_type=GripperState.OPEN),
            self.tool_center_point_goal(target=path.retreat, arm=self.arm),
        ]

    def _move_fingers_at(
        self, *, target: Pose3Dimensional, state_type: GripperState
    ) -> Parallel:
        """
        :param target: Where the gripper goes or stays meanwhile.
        :param state_type: The state to bring the fingers into, which cloth between
            them may stop short of it.
        :return: The step moving the fingers there.
        """
        return Parallel(
            nodes=[
                self.gripper_goal_type.create_gripper_goal(
                    configuration=self.arm.end_effector.default_configuration(
                        state_type=state_type
                    ),
                    tolerate_finger_stall=state_type is GripperState.CLOSE,
                ),
                self.tool_center_point_goal(target=target, arm=self.arm),
            ]
        )

    def _carrying_goal(self, *, target: Pose3Dimensional) -> CartesianPose:
        """
        :param target: A waypoint to carry the cloth past.
        :return: The goal passing it, which does not stop there.
        """
        goal = self.tool_center_point_goal(
            target=target,
            arm=self.arm,
            cruise_linear_velocity=self.motion.carrying_velocity,
        )
        goal.position_threshold = self.motion.waypoint_tolerance
        return goal

    @property
    def variable_poses(self) -> list[Pose3Dimensional]:
        """
        Differs from
        :attr:`~coraplex.robot_plans.mixins.HasVariablePoses.variable_poses` in holding
        no pose before this stage expanded.
        """
        return [pose for path in self._paths for pose in path.poses]

    def compute_world_access(self) -> WorldAccess:
        """
        Differs from :meth:`~cramph.node.StatechartNode.compute_world_access` in also
        reading where the robot stands and the T-shirt is attached, since the moves are
        worked out from there when the stage starts.
        """
        return (
            super()
            .compute_world_access()
            .union_with(
                other=WorldAccess(
                    read_frames=frozenset({self.robot.root, self.t_shirt.root})
                )
            )
        )

    def on_start(self) -> None:
        """
        Differs from :meth:`~coraplex.robot_plans.actions.base.Action.on_start` in also
        setting the paths of the moves from where the landmarks lie now.

        :raises LandmarkPositionUnknown: If the position of a landmark the stage depends
            on is not known.
        """
        super().on_start()
        for variable_path, move in zip(self._paths, self.stage.moves):
            for variable_pose, pose in zip(
                variable_path.poses, self._path_of(move=move).poses
            ):
                self.set_variable_pose(variable_pose=variable_pose, value=pose)

    def _path_of(self, *, move: FoldMove) -> FoldPath:
        """
        :param move: A move of the stage.
        :return: The path making it from where the landmarks and the robot are now.
        """
        root = self.world.root
        grasped = move.grasped.world_position(t_shirt=self.t_shirt)
        target = move.target(t_shirt=self.t_shirt)
        half_way = (target - grasped) / 2.0
        middle = grasped + half_way
        from_base = middle - self.robot.root.global_pose.position
        orientation = RotationMatrix.from_rpy(
            pitch=self.motion.pinch_pitch,
            yaw=math.atan2(float(from_base.y), float(from_base.x)),
            reference_frame=root,
        ).quaternion

        def hand_above(point: Point3Dimensional, height: float) -> Pose3Dimensional:
            """
            :param point: A point in the world's root frame.
            :param height: How far above it the fingers meet, in metres.
            :return: The tool frame goal bringing them there.
            """
            return self.arm.end_effector.tool_frame_goal_for_grasp(
                grasp_pose=Pose3Dimensional(
                    position=point + Vector3Dimensional(z=height, reference_frame=root),
                    orientation=orientation,
                    reference_frame=root,
                )
            )

        arc_height = min(float(half_way.norm()), self.motion.maximum_arc_height)
        carrying_height = self.motion.pinch_height + self.motion.lift_height
        return FoldPath(
            approach=hand_above(grasped, self.motion.approach_height),
            pinch=hand_above(grasped, self.motion.pinch_height),
            carry=[
                hand_above(
                    middle - half_way * math.cos(angle),
                    carrying_height + arc_height * math.sin(angle),
                )
                for angle in np.linspace(0.0, math.pi, self.motion.waypoint_count + 1)
            ],
            release=hand_above(target, self.motion.pinch_height),
            retreat=hand_above(target, self.motion.approach_height),
        )


@dataclass(eq=False, repr=False, kw_only=True)
class FoldTShirtAction(SequentialAction, HasFoldingParameters, ABC):
    """
    Folds a T-shirt that lies spread out, front or back up, by one strategy, from where
    the robot stands.

    Left and right are the wearer's.
    """

    @classproperty
    @abstractmethod
    def stages(cls) -> tuple[FoldStage, ...]:
        """
        The stages of the folding, in the order they are made.
        """

    def create_steps(self) -> list[StatechartNode]:
        return [
            FoldStageAction(
                t_shirt=self.t_shirt, arm=self.arm, motion=self.motion, stage=stage
            )
            for stage in self.stages
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class TwoFoldAction(FoldTShirtAction):
    """
    Folds the T-shirt twice: the neck middle onto the hem middle, then the left hem
    corner onto the right one.
    """

    @classproperty
    def stages(cls) -> tuple[FoldStage, ...]:
        return (
            FoldStage(
                moves=(
                    FoldMove(
                        grasped=GarmentPoint.neck_middle,
                        placement=OntoPoint(point=GarmentPoint.hem_middle),
                    ),
                )
            ),
            FoldStage.from_landmarks(
                landmarks=(TShirtLandmark.LEFT_HEM,),
                placement=OntoPoint(
                    point=GarmentPoint.from_landmark(landmark=TShirtLandmark.RIGHT_HEM)
                ),
            ),
        )


@dataclass(eq=False, repr=False, kw_only=True)
class SleevesInFoldingAction(FoldTShirtAction, ABC):
    """
    Folds the T-shirt by folding each sleeve onto the body first, as FoldNet's T-shirt
    demonstrations do.
    """

    @classproperty
    def sleeves_in(cls) -> tuple[FoldStage, FoldStage]:
        """
        The stages folding each sleeve onto the body over the line from its shoulder to
        the hem corner below, right sleeve first.
        """
        return tuple(
            FoldStage.from_landmarks(
                landmarks=(sleeve_top, sleeve_bottom),
                placement=AcrossLine(
                    start=GarmentPoint.from_landmark(landmark=shoulder),
                    end=GarmentPoint.from_landmark(landmark=hem),
                ),
            )
            for sleeve_top, sleeve_bottom, shoulder, hem in (
                (
                    TShirtLandmark.RIGHT_SLEEVE_TOP,
                    TShirtLandmark.RIGHT_SLEEVE_BOTTOM,
                    TShirtLandmark.RIGHT_SHOULDER,
                    TShirtLandmark.RIGHT_HEM,
                ),
                (
                    TShirtLandmark.LEFT_SLEEVE_TOP,
                    TShirtLandmark.LEFT_SLEEVE_BOTTOM,
                    TShirtLandmark.LEFT_SHOULDER,
                    TShirtLandmark.LEFT_HEM,
                ),
            )
        )


@dataclass(eq=False, repr=False, kw_only=True)
class SleevesInBottomUpAction(SleevesInFoldingAction):
    """
    FoldNet's *T-Shirt-1*: the sleeves are folded in, then the bottom half is folded up
    onto the top.
    """

    @classproperty
    def stages(cls) -> tuple[FoldStage, ...]:
        bottom_up = AcrossLine(
            start=GarmentPoint(
                landmarks=(TShirtLandmark.RIGHT_HEM, TShirtLandmark.RIGHT_SHOULDER)
            ),
            end=GarmentPoint(
                landmarks=(TShirtLandmark.LEFT_HEM, TShirtLandmark.LEFT_SHOULDER)
            ),
        )
        return (
            *cls.sleeves_in,
            FoldStage.from_landmarks(
                landmarks=(TShirtLandmark.RIGHT_HEM, TShirtLandmark.LEFT_HEM),
                placement=bottom_up,
            ),
        )


@dataclass(eq=False, repr=False, kw_only=True)
class SleevesInSideOverAction(SleevesInFoldingAction):
    """
    FoldNet's *T-Shirt-2*: the sleeves are folded in, then the left half is folded over
    the centre line onto the right half.
    """

    @classproperty
    def stages(cls) -> tuple[FoldStage, ...]:
        centre_line = AcrossLine(
            start=GarmentPoint.neck_middle, end=GarmentPoint.hem_middle
        )
        return (
            *cls.sleeves_in,
            FoldStage.from_landmarks(
                landmarks=(TShirtLandmark.LEFT_SHOULDER, TShirtLandmark.LEFT_HEM),
                placement=centre_line,
            ),
        )
