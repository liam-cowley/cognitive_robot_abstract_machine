"""
Folds T-shirts twice and slides them aside in one flowing motion. One statechart, compiled before the first T-shirt,
holds the whole cycle: its goals are read from what the camera sees as each motion starts, so nothing waits for planning.
Run with DEMO=fast_fold_demo.py ./run.sh OUT
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections.abc import Callable
from datetime import timedelta
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation, Slerp

import measured
import topdown
import topdown22
from cloth_edges import ClothEdgeDetector
from coraplex.robot_plans.actions.core.robot_body import MoveManipulatorAction
from coraplex.robot_plans.plan_transformations import SimulationWeldRelease
from coraplex.plans.executors import PlanExecutor
from cramph.composites import Parallel, Sequence
from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.node import StatechartNode, SucceedsOnObservingTrue
from cramph.statechart import Statechart
from giskardpy.motion_statechart.weights import DefaultWeights
from giskardpy.qp.qp_controller_config import QPControllerConfig
from giskardpy.motion_statechart.binding_policy import GoalBindingPolicy
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPose,
    CartesianPosition,
)
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList
from keypoint_fold_demo import (
    NECK_MIDDLE,
    WAIST_LEFT,
    WAIST_RIGHT,
    KeypointFoldingDemonstration,
    PinClothToGripper,
    SeenKeypoints,
    TurnHeadTowards,
)
from demo import (
    GraspWeldingPlanExecutor,
)  # found through the path keypoint_fold_demo adds
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Pose
from semantic_digital_twin.datastructures.definitions import (
    GripperState,
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import TShirt
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.cloth import ClothSheet
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

# %% goals read as a motion starts


@dataclass(eq=False, repr=False, kw_only=True)
class SeenPosition(CartesianPosition):
    """Moves a link to a point that is looked up when the task starts, not when it is compiled."""

    displacement: Callable[[], NDArray[np.float64]]
    """How far, in the root's frame, the goal lies from the one the task was compiled with."""

    def on_start(self) -> None:
        super().on_start()
        binding = self._goal_reference_frame_binding
        root_T_goal = binding._bound_root_T_tip.copy()
        root_T_goal[:3, 3] += self.displacement()
        binding._set_root_T_tip(root_T_tip=root_T_goal)


@dataclass(eq=False, repr=False, kw_only=True)
class SeenPose(CartesianPose):
    """A pose whose position is looked up when the motion starts."""

    displacement: Callable[[], NDArray[np.float64]]
    """How far, in the root's frame, the goal lies from the one the pose was compiled with."""

    def create_tasks(self) -> list[StatechartNode]:
        position, orientation = super().create_tasks()
        return [
            SeenPosition(
                name=position.name,
                kinematic_chain=position.kinematic_chain,
                goal_point=position.goal_point,
                cruise_velocity=position.cruise_velocity,
                threshold=position.threshold,
                weight=position.weight,
                goal_binding_policy=position.goal_binding_policy,
                displacement=self.displacement,
            ),
            # reaching the point comes first: the hand tilts where the T-shirt lies farther off than expected
            replace(
                orientation,
                weight=min(
                    orientation.weight, DefaultWeights.WEIGHT_COLLISION_AVOIDANCE
                ),
            ),
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class MoveHandToSeenPoint(MoveManipulatorAction):
    """Moves the hand to a point looked up when the motion starts, counting as done within its thresholds."""

    speed: float
    """How fast the hand moves at most, in metres per second."""
    displacement: Callable[[], NDArray[np.float64]]
    """How far the goal lies from :attr:`goal_pose` once the motion starts."""
    base_pose: Pose
    """Where the base is drawn to meanwhile, displaced alike; the motion does not wait for it."""
    arm_posture: JointState
    """What the lift and the arm are drawn to meanwhile; the motion does not wait for it either."""

    def create_goal(self) -> StatechartNode:
        goal = SeenPose(
            kinematic_chain=KinematicChain(
                root=self.controlled_root, tip=self.arm.end_effector.tool_frame
            ),
            goal_pose=self.goal_pose,
            position_threshold=self.position_threshold,
            orientation_threshold=self.orientation_threshold,
            goal_binding_policy=GoalBindingPolicy.Bind_on_start,
            cruise_linear_velocity=self.speed,
            displacement=self.displacement,
        )
        goal.add_node(
            node=SeenPose(
                kinematic_chain=KinematicChain(
                    root=self.controlled_root, tip=self.robot.root
                ),
                goal_pose=self.base_pose,
                position_threshold=10.0,
                orientation_threshold=10.0,
                goal_binding_policy=GoalBindingPolicy.Bind_on_start,
                weight=DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE,
                displacement=self.displacement,
            )
        )
        goal.add_node(
            node=JointPositionList(
                goal_state=self.arm_posture,
                threshold=10.0,
                weight=DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE,
            )
        )
        return goal


@dataclass(eq=False, repr=False, kw_only=True)
class Do(SucceedsOnObservingTrue, StatechartNode):
    """
    Runs something once, and is done when the time it took has passed on the robot's clock as well: a simulation stands
    still while a model computes, the robot does not.
    """

    work: Callable[[], None]
    """What to run."""
    clock: Callable[[], float]
    """The robot's time, in seconds."""
    takes_time: bool = True
    """Whether the robot's clock has to catch up; False for what only the simulation needs."""
    _done_at: float | None = field(default=None, init=False, repr=False)
    """The robot's time from which on the work counts as done; None until it ran."""

    def on_start(self) -> None:
        super().on_start()
        self._done_at = None

    def on_tick(self) -> ObservationStateValue:
        if self._done_at is None:
            begin, wall = self.clock(), time.perf_counter()
            self.work()
            self._done_at = begin + (
                time.perf_counter() - wall if self.takes_time else 0.0
            )
        return (
            ObservationStateValue.TRUE
            if self.clock() >= self._done_at
            else ObservationStateValue.UNKNOWN
        )


# %% what is known of the T-shirt


@dataclass(kw_only=True)
class TShirtPoints:
    """Where the points the robot grasps lie on the table: along it, and out towards the robot, in metres."""

    neck: NDArray[np.float64]
    """The middle of the neck hem."""
    left: NDArray[np.float64]
    """The hem corner on the robot's left."""
    right: NDArray[np.float64]
    """The hem corner on the robot's right."""

    left_edge: NDArray[np.float64] | None = None
    """Where to grasp the edge on the robot's left, level with the cloth's middle; None if it was not seen."""
    right_edge: NDArray[np.float64] | None = None
    """The point of the edge on the robot's right to lay :attr:`left_edge` on; None if it was not seen."""

    @property
    def left_side(self) -> NDArray[np.float64]:
        """Where the second fold grasps: the left edge, or the left hem corner while no edge is known."""
        return self.left if self.left_edge is None else self.left_edge

    @property
    def right_side(self) -> NDArray[np.float64]:
        """Where the second fold ends: the right edge, or the right hem corner while no edge is known."""
        return self.right if self.right_edge is None else self.right_edge

    @property
    def hem(self) -> NDArray[np.float64]:
        """The middle of the hem."""
        return (self.left + self.right) / 2


# %% the controller


@dataclass(kw_only=True)
class RealisticallyControlledPlanExecutor(GraspWeldingPlanExecutor):
    """Drives the simulated robot with the controller Giskard is set up with for the real HSR, see `hsr_velocity.py`."""

    def create_qp_controller_config(self) -> QPControllerConfig:
        return QPControllerConfig(
            target_frequency=40, braking_time=timedelta(seconds=0.35), verbose=False
        )


# %% the demonstration


@dataclass(kw_only=True)
class FastFoldingDemonstration(KeypointFoldingDemonstration):
    """Folds T-shirts on the folding table twice and slides them aside, as fast as the HSR and the cloth allow."""

    robot_start_pose: HomogeneousTransformationMatrix | None = None
    """Where the base starts; None is where a cycle ends."""
    postures_file: str = "fold_postures.json"
    """Where the base stands and how the hand points at each step, computed for the shortest cycle."""
    clearance: float = 0.06
    """How high above the table the hand passes on its way to a grasp."""
    arc_height_share: float = 1.0
    """How high the hand rises over a fold, as a share of the half circle's radius."""
    second_corner_lift: float = 0.0
    """As :attr:`corner_lift`, for the second fold: lifted higher, the hand would pull the lower half along."""
    second_landing_short: float = 0.0
    """How far before the right edge the left one is laid down, as the lower half is drawn in while it is carried."""
    second_arc_height_share: float = 0.9
    """As :attr:`arc_height_share`, for the second fold."""
    arc_waypoints: int = 8
    """Into how many straight moves the half circle of a fold is split."""
    arc_tolerance: float = 0.04
    """How near, in metres, the hand passes the waypoints of a half circle."""
    lifting_tolerance: float = 0.015
    """How near, in metres, the hand comes to the lifted corner's place before it carries it over."""
    fold_speed: float = 0.6
    """How fast the hand carries the cloth at most, in metres per second."""
    travel_speed: float = 0.8
    """How fast the empty hand moves at most, in metres per second."""
    drag_speed: float = 0.4
    """How fast the pressing hand drags the folded T-shirt at most, in metres per second."""
    landing_short: float = 0.015
    """How far before the hem the neck is laid down, so the landing hand does not push the T-shirt away."""
    edge_detector: ClothEdgeDetector = field(default_factory=ClothEdgeDetector)
    """Finds the edges of the once folded T-shirt."""
    edge_grip: float = 0.01
    """How far inside an edge, in metres, the fingers take it."""
    largest_slip: float = 0.12
    """How far, in metres, a hem corner may lie from where it was last seen, or is expected at first, to be believed."""
    executor_type: type[PlanExecutor] = RealisticallyControlledPlanExecutor
    """What drives the robot."""
    finger_tolerance: float = 0.12
    """How near, in radians, the hand motor comes to where it is sent before the robot moves on."""
    cloth_free_tolerance: float = 0.27
    """As :attr:`finger_tolerance` as the fingers open: the cloth is free, and the hand leaves, before they are fully open."""
    grasp_opening: float = 0.45
    """How far, in radians of the hand motor, the fingers open to grasp cloth or let go of it."""
    slide: float = 0.38
    """How far along the table the folded T-shirt is slid, to clear the place for the next one."""
    pressing_height: float = 0.005
    """Where the hand is sent as it slides the folded T-shirt: into the cloth, so it presses the layers together."""
    pressing_yield: float = 0.03
    """How far, in metres, the cloth may hold the pressing hand off where it is sent."""
    passing_tolerance: float = 0.05
    """How near, in metres, the hand passes a waypoint it does not stop at."""
    laid_out_shift: float = 0.0
    """How far along the table, unknown to the robot, the T-shirt lies from where it is expected."""
    laid_out_turn: float = 0.0
    """How far, in degrees and unknown to the robot, the T-shirt is turned."""
    shirts_to_fold: int = 1
    """How many T-shirts to fold; the last is folded but not set aside."""

    def __post_init__(self) -> None:
        self.postures = {
            p["name"]: p
            for p in json.loads(
                (Path(__file__).parent / self.postures_file).read_text()
            )
        }
        if self.robot_start_pose is None:
            x, y, yaw = self.postures["up"]["q"][:3]
            self.robot_start_pose = HomogeneousTransformationMatrix.from_xyz_rpy(
                x=x, y=y, yaw=yaw
            )
        super().__post_init__()
        self.points = self.expected_points

    @property
    def flat_t_shirt_pose(self) -> HomogeneousTransformationMatrix:
        """Differs from the overridden property in lying off the place the robot expects."""
        expected = super().flat_t_shirt_pose.to_np()
        middle = self.on_table(x=self.shirt_offset_along_table, y=0.15, z=0.0)
        turn, c, s_ = (
            np.eye(4),
            math.cos(math.radians(self.laid_out_turn)),
            math.sin(math.radians(self.laid_out_turn)),
        )
        turn[:2, :2] = [[c, -s_], [s_, c]]
        turn[:2, 3] = (
            middle[:2]
            - turn[:2, :2] @ middle[:2]
            + (
                self.on_table(x=self.laid_out_shift, y=0.0, z=0.0)
                - self.on_table(x=0.0, y=0.0, z=0.0)
            )[:2]
        )
        moved = turn @ expected
        return HomogeneousTransformationMatrix(data=moved)

    @property
    def clock(self) -> float:
        return float(self.simulation.simulator.current_simulation_time)

    @property
    def expected_points(self) -> TShirtPoints:
        """Where the points of a T-shirt lie when it is laid out as expected."""
        along = self.shirt_offset_along_table
        return TShirtPoints(
            neck=np.array([along, 0.29]),
            left=np.array([along + 0.136, 0.0]),
            right=np.array([along - 0.136, 0.0]),
        )

    # %% the camera

    def garment_box(
        self, *, image: NDArray[np.uint8], name: str
    ) -> tuple[float, float, float, float] | None:
        """
        As the overridden method, with the detector's network on the graphics card, and of all T-shirts in view the one
        lying where the robot is to fold it, not one it has set aside.
        """
        first = self.garment_detector is None
        box = super().garment_box(image=image, name=name)
        if first:
            network = self.garment_detector.model.to("cuda")

            def on_graphics_card(**inputs: torch.Tensor) -> dict[str, torch.Tensor]:
                """:return: What the detector's network gives for inputs in main memory, back in main memory."""
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    outputs = network(**{k: v.to("cuda") for k, v in inputs.items()})
                for key in ("logits", "pred_boxes"):
                    outputs[key] = outputs[key].float().cpu()
                return outputs

            self.garment_detector.model = on_graphics_card
        u, v = self.pixel_of(
            point=self.on_table(
                x=float(self.points.hem[0]),
                y=float(self.points.hem[1]) + 0.08,
                z=self.folding_table_scale.z,
            )
        )
        covering = [
            d
            for d in self.log[f"{name}_detections"]
            if d["box"][0] <= u <= d["box"][0] + d["box"][2]
            and d["box"][1] <= v <= d["box"][1] + d["box"][3]
        ]
        if not covering:
            return box
        return tuple(
            float(value)
            for value in max(covering, key=lambda d: d["confidence"])["box"]
        )

    @property
    def camera_index(self) -> int:
        return mujoco.mj_name2id(
            self.simulation.simulator._mj_model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            self.head_camera_mount.name,
        )

    def pixel_of(self, *, point: NDArray[np.float64]) -> tuple[float, float]:
        """:return: The pixel the head camera sees a point of the world at."""
        data = self.simulation.simulator._mj_data
        right, up, back = data.cam_xmat[self.camera_index].reshape(3, 3).T @ (
            point - data.cam_xpos[self.camera_index]
        )
        focal_x, focal_y = self.head_camera_mount.focal_pixel
        width, height = self.head_camera_mount.resolution
        return width / 2 + focal_x * right / -back, height / 2 - focal_y * up / -back

    def on_table_top_behind(self, *, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        :return: Where the camera's line of sight through a point meets the table top. A hem corner lies on the table, so
            this places it even where the depth image shows the arm or the edge beside it.
        """
        camera = self.simulation.simulator._mj_data.cam_xpos[self.camera_index]
        reach = (self.folding_table_scale.z - camera[2]) / (point[2] - camera[2])
        return self.in_table(point=camera + reach * (point - camera))[:2]

    def plausible_corners(
        self, *, corners: list[NDArray[np.float64]]
    ) -> list[NDArray[np.float64]]:
        """
        :return: The right and the left hem corner. One that lies farther from where it was than cloth slips takes the
            other's shift instead; if both do, they are taken to lie where they were.
        """
        known = [self.points.right, self.points.left]
        shifts = [corner - before for corner, before in zip(corners, known)]
        slipped = [
            shift for shift in shifts if np.linalg.norm(shift) < self.largest_slip
        ]
        self.log.setdefault("implausible_corners", []).append(2 - len(slipped))
        if len(slipped) == 2:
            return corners
        common = np.mean(slipped, axis=0) if slipped else np.zeros(2)
        return [
            corner if np.linalg.norm(shift) < self.largest_slip else before + common
            for corner, before, shift in zip(corners, known, shifts)
        ]

    def find_side_edges(self, *, name: str, seen: SeenKeypoints) -> None:
        """Add to :attr:`points` where the folded T-shirt's left and right edges are taken, if both are in view."""
        table_T_world = self.folding_table_pose.inverse().to_np()
        table_points = (
            seen.image_points_world @ table_T_world[:3, :3].T + table_T_world[:3, 3]
        )
        table_points[..., 2] -= self.folding_table_scale.z
        cloth = self.edge_detector.cloth_mask(image=seen.image, box=seen.box)
        found = self.edge_detector.find_edges(
            cloth=cloth, depth=seen.depth, table_points=table_points
        )
        towards_left = self.points.left - self.points.right
        towards_left /= np.linalg.norm(towards_left)
        left = found and found.side_point(direction=towards_left)
        right = found and found.side_point(direction=-towards_left)
        self.log[f"{name}_edges"] = {"left": str(left), "right": str(right)}
        if left is None or right is None:
            return
        self.points.left_edge = left - self.edge_grip * towards_left
        self.points.right_edge = right + self.edge_grip * towards_left

    def look(self, *, name: str, at_edges: bool = False) -> StatechartNode:
        """
        :param at_edges: Whether to find the side edges of the folded T-shirt as well.
        :return: A node finding the T-shirt's points in the camera's current image.
        """

        def find() -> None:
            """Update :attr:`points` from the camera's current image."""
            seen = self.see_keypoints(name=name)
            self.seen[name] = seen
            corners = [
                self.on_table_top_behind(point=seen.world_points[k])
                for k in (WAIST_LEFT, WAIST_RIGHT)
            ]
            seen.world_points[[WAIST_LEFT, WAIST_RIGHT]] = [
                self.on_table(x=c[0], y=c[1], z=self.folding_table_scale.z)
                for c in corners
            ]
            right, left = self.plausible_corners(
                corners=sorted(corners, key=lambda c: c[0])
            )
            neck = self.in_table(
                point=self.onto_table(point=seen.world_points[NECK_MIDDLE]).to_np()[:3]
            )[:2]
            self.points = TShirtPoints(neck=neck, left=left, right=right)
            if at_edges:
                self.find_side_edges(name=name, seen=seen)

        return Sequence(
            nodes=[
                Do(work=find, clock=lambda: self.clock),
                Do(
                    work=lambda: self.report(name=name, seen=self.seen[name]),
                    clock=lambda: self.clock,
                    takes_time=False,
                ),
            ]
        )

    def head_on_t_shirt(
        self, *, world: World, past_the_arm: bool = False
    ) -> StatechartNode:
        """:return: A node turning the head camera to where the T-shirt lies, or to its right with the arm on its left."""
        along = self.shirt_offset_along_table - (0.10 if past_the_arm else 0.0)
        p = self.on_table(x=along, y=0.12, z=self.folding_table_scale.z)
        return TurnHeadTowards(
            look_target=Pose.from_xyz_rpy(
                x=float(p[0]), y=float(p[1]), z=float(p[2]), reference_frame=world.root
            )
        )

    def head_ahead(
        self, *, world: World, posture: str, past_the_arm: bool = False
    ) -> StatechartNode:
        """:return: A node turning the head already to where the T-shirt will lie once the base stands as in a posture."""
        x, y, yaw = self.postures[posture]["q"][:3]
        target = self.on_table(
            x=self.shirt_offset_along_table - (0.10 if past_the_arm else 0.0),
            y=0.12,
            z=0.0,
        )
        pan = math.remainder(math.atan2(target[1] - y, target[0] - x) - yaw, math.tau)
        return JointPositionList(
            goal_state=JointState(
                connections=[world.get_connection_by_name("head_pan_joint")],
                target_values=[pan],
            ),
            threshold=0.1,
        )

    # %% the parts of a motion

    def fingers(
        self, *, arm: Arm, opening: float, tolerance: float | None = None
    ) -> StatechartNode:
        """:return: A node driving the hand motor to `opening`, 0 being closed, and freeing the cloth as it opens."""
        hand = arm.end_effector
        state = hand.get_joint_state_by_type(
            GripperState.OPEN if opening else GripperState.CLOSE
        )
        move = JointPositionList(
            goal_state=JointState(
                connections=[
                    c for c in state.connections if "hand_motor" in c.name.name
                ],
                target_values=[opening],
            ),
            threshold=tolerance or self.finger_tolerance,
        )
        if not opening:
            return move
        return Sequence(
            nodes=[
                move,
                SimulationWeldRelease(simulation=self.simulation, body=hand.tool_frame),
            ]
        )

    def arm_joints(self, *, arm: Arm, posture: str) -> JointState:
        """:return: The lift's and the arm's joints as they are in a posture of the shortest cycle."""
        angles = dict(
            zip(
                (
                    "arm_lift_joint",
                    "arm_flex_joint",
                    "arm_roll_joint",
                    "wrist_flex_joint",
                    "wrist_roll_joint",
                ),
                self.postures[posture]["q"][3:],
            )
        )
        connections = [
            c
            for c in arm.get_joint_state_by_type(StaticJointState.PARK).connections
            if c.name.name in angles
        ]
        return JointState(
            connections=connections,
            target_values=[angles[c.name.name] for c in connections],
        )

    def pose_of(
        self,
        *,
        world: World,
        position: NDArray[np.float64] | list[float],
        rotation: NDArray[np.float64],
    ) -> Pose:
        """:return: A pose in the world of a position and a rotation matrix."""
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = rotation, position
        return HomogeneousTransformationMatrix(
            data=matrix, reference_frame=world.root
        ).pose

    def hand(
        self,
        *,
        arm: Arm,
        world: World,
        posture: str,
        to: Callable[[], NDArray[np.float64]],
        height: float,
        speed: float,
        tolerance: float | None = None,
    ) -> StatechartNode:
        """
        :return: A move of the hand to `height` above a point on the table, looked up as it starts, turned and with the base
            standing as in the named posture of the shortest cycle.
        """
        planned = self.postures[posture]

        def world_point() -> NDArray[np.float64]:
            """:return: Where in the world the hand is to go, as far as is known now."""
            along, out = to()
            return self.on_table(
                x=float(along), y=float(out), z=self.folding_table_scale.z + height
            )

        expected = self.on_table(
            x=planned["along"], y=planned["out"], z=self.folding_table_scale.z + height
        )
        x, y, yaw = planned["q"][:3]
        turned = np.array(
            [
                [math.cos(yaw), -math.sin(yaw), 0],
                [math.sin(yaw), math.cos(yaw), 0],
                [0, 0, 1],
            ]
        )
        return MoveHandToSeenPoint(
            arm=arm,
            speed=speed,
            displacement=lambda: world_point() - expected,
            position_threshold=tolerance or self.hand_position_tolerance,
            orientation_threshold=0.6,
            goal_pose=self.pose_of(
                world=world, position=expected, rotation=np.array(planned["R"])
            ),
            base_pose=self.pose_of(world=world, position=[x, y, 0.0], rotation=turned),
            arm_posture=self.arm_joints(arm=arm, posture=posture),
        )

    # %% the cycle

    def pinch(
        self,
        *,
        move: Callable[..., StatechartNode],
        arm: Arm,
        t_shirt: TShirt,
        posture: str,
        at: Callable[[], NDArray[np.float64]],
    ) -> list[StatechartNode]:
        """:return: The steps closing the fingers on the cloth below the hand."""
        return [
            move(posture, at, self.pinch_height, self.travel_speed),
            self.fingers(arm=arm, opening=0.0),
            PinClothToGripper(
                simulation=self.simulation,
                cloth=t_shirt.get_simulator_property_of_type(ClothSheet),
                arm=arm,
                pinch_radius=self.pinch_radius,
            ),
        ]

    def carry(
        self,
        *,
        move: Callable[..., StatechartNode],
        start: str,
        end: str,
        from_point: Callable[[], NDArray[np.float64]],
        to_point: Callable[[], NDArray[np.float64]],
        lift: float,
        height_share: float,
    ) -> list[StatechartNode]:
        """:return: The steps taking the pinched cloth over a half circle from one point to the other."""

        def on_arc(angle: float) -> Callable[[], NDArray[np.float64]]:
            """:return: The point below the half circle at `angle`, looked up when called."""
            return lambda: (
                (from_point() + to_point()) / 2
                + (from_point() - to_point()) / 2 * math.cos(angle)
            )

        radius = float(np.linalg.norm(from_point() - to_point())) / 2
        lifted = self.pinch_height + lift
        steps = [
            move(
                f"{start} lifted",
                from_point,
                lifted,
                self.fold_speed,
                self.lifting_tolerance,
            )
        ]
        for angle in np.linspace(0, math.pi, self.arc_waypoints + 1)[1:]:
            posture = self.arc_posture(start=start, end=end, angle=float(angle))
            height = lifted + height_share * radius * math.sin(angle)
            steps.append(
                move(
                    posture,
                    on_arc(float(angle)),
                    height,
                    self.fold_speed,
                    self.arc_tolerance,
                )
            )
        return [*steps, move(end, to_point, self.pinch_height, self.fold_speed)]

    def arc_posture(self, *, start: str, end: str, angle: float) -> str:
        """
        :return: The name of the posture at `angle` on a fold's half circle, between the nearest two of the shortest
            cycle's.
        """
        knots = [f"{start} lifted", f"{start} arc 1", f"{start} arc 2", end]
        place = angle / math.pi * (len(knots) - 1)
        index = min(int(place), len(knots) - 2)
        before, after = (self.postures[knots[k]] for k in (index, index + 1))
        share = place - index
        name = f"{start} at {math.degrees(angle):.0f} degrees"
        blend = {
            key: (1 - share) * np.array(before[key]) + share * np.array(after[key])
            for key in ("along", "out", "height", "q")
        }
        turns = Slerp([0, 1], Rotation.from_matrix([before["R"], after["R"]]))
        self.postures[name] = {**blend, "name": name, "R": turns(share).as_matrix()}
        return name

    def cycle(
        self, *, world: World, arm: Arm, t_shirt: TShirt, number: int
    ) -> list[StatechartNode]:
        """:return: The steps folding one T-shirt and, unless it is the last, sliding it aside for the next."""

        def move(
            posture: str,
            to: Callable[[], NDArray[np.float64]],
            height: float,
            speed: float,
            tolerance: float | None = None,
        ) -> StatechartNode:
            """:return: A move of this cycle's hand, see :meth:`hand`."""
            return self.hand(
                arm=arm,
                world=world,
                posture=posture,
                to=to,
                height=height,
                speed=speed,
                tolerance=tolerance,
            )

        neck, hem, left, right = (
            (lambda: self.points.neck),
            (lambda: self.points.hem + np.array([0.0, self.landing_short])),
            (lambda: self.points.left_side),
            (
                lambda: (
                    self.points.right_side + np.array([self.second_landing_short, 0.0])
                )
            ),
        )
        aside = lambda: self.points.right_side - np.array([self.slide, 0.0])
        let_go = lambda: self.fingers(
            arm=arm, opening=self.grasp_opening, tolerance=self.cloth_free_tolerance
        )
        open_fingers = lambda: self.fingers(arm=arm, opening=self.grasp_opening)
        steps = [
            Do(
                work=lambda: setattr(self, "points", self.expected_points),
                clock=lambda: self.clock,
                takes_time=False,
            ),
            self.note(f"{number}. neck onto hem"),
            # the hand sets off to where the T-shirt is expected while the picture is looked at
            Parallel(
                nodes=[
                    self.look(name=f"spread_{number}"),
                    move(
                        "above neck",
                        neck,
                        self.clearance,
                        self.travel_speed,
                        self.passing_tolerance,
                    ),
                    open_fingers(),
                ]
            ),
            *self.pinch(move=move, arm=arm, t_shirt=t_shirt, posture="neck", at=neck),
            Parallel(
                nodes=[
                    Sequence(
                        nodes=self.carry(
                            move=move,
                            start="neck",
                            end="hem",
                            from_point=neck,
                            to_point=hem,
                            lift=self.corner_lift,
                            height_share=self.arc_height_share,
                        )
                    ),
                    self.head_ahead(world=world, posture="look", past_the_arm=True),
                ]
            ),
            let_go(),
            Parallel(
                nodes=[
                    move("look", left, 0.12, self.travel_speed, 0.03),
                    open_fingers(),
                    self.head_on_t_shirt(world=world, past_the_arm=True),
                ]
            ),
            self.note(f"{number}. left hem corner onto the right"),
            Parallel(
                nodes=[
                    self.look(name=f"folded_once_{number}", at_edges=True),
                    move("left", left, 0.05, self.travel_speed, self.passing_tolerance),
                ]
            ),
            *self.pinch(move=move, arm=arm, t_shirt=t_shirt, posture="left", at=left),
            *self.carry(
                move=move,
                start="left",
                end="right",
                from_point=left,
                to_point=right,
                lift=self.second_corner_lift,
                height_share=self.second_arc_height_share,
            ),
        ]
        cloth = t_shirt.get_simulator_property_of_type(ClothSheet)
        save_cloth = Do(
            work=lambda: np.save(
                self.output / f"folded_{number}.npy",
                self.simulation.cloth_vertex_positions(cloth=cloth),
            ),
            clock=lambda: self.clock,
            takes_time=False,
        )
        if number == self.shirts_to_fold and number > 1:
            return [*steps, let_go(), save_cloth]
        return [
            *steps,
            self.note(f"{number}. slide aside"),
            # the hand keeps the corner it carried, pressed onto the one below, and takes the folded T-shirt along
            Parallel(
                nodes=[
                    move(
                        "aside",
                        aside,
                        self.pressing_height,
                        self.drag_speed,
                        self.pressing_yield,
                    ),
                    self.head_ahead(world=world, posture="up"),
                ]
            ),
            let_go(),
            Parallel(
                nodes=[
                    move("up", aside, 0.12, self.travel_speed, self.passing_tolerance),
                    open_fingers(),
                    self.head_on_t_shirt(world=world),
                ]
            ),
            save_cloth,
            Do(
                work=self.lay_out_next_t_shirt,
                clock=lambda: self.clock,
                takes_time=False,
            ),
            self.note(f"{number}. done, the next T-shirt lies ready"),
        ]

    def note(self, phase: str) -> StatechartNode:
        return Do(
            work=lambda: self.mark_phase(phase=phase),
            clock=lambda: self.clock,
            takes_time=False,
        )

    def get_ready(self, *, world: World, arm: Arm) -> list[StatechartNode]:
        """:return: The steps before the first cycle: the lift up, the hand and the head where a cycle ends."""
        robot = world.get_semantic_annotations_by_type(HSRB)[0]
        return [
            JointPositionList(
                goal_state=robot.get_torso().get_joint_state_by_type(TorsoState.HIGH),
                threshold=0.02,
            ),
            JointPositionList(
                goal_state=self.arm_joints(arm=arm, posture="up"), threshold=0.05
            ),
            self.hand(
                arm=arm,
                world=world,
                posture="up",
                to=lambda: np.array(
                    [self.postures["up"]["along"], self.postures["up"]["out"]]
                ),
                height=0.12,
                speed=0.4,
            ),
            self.head_on_t_shirt(world=world),
        ]

    def perform_plan(self, world: World) -> None:
        self.seen = {}
        self.find_landmark_vertices()
        self.load_keypoint_model()
        self.start_recording()
        self.mark_phase(phase="0. get ready, once")
        for _ in range(3):  # loads the models, once
            self.see_keypoints(name="warm_up")
        wall = time.time()
        shirts = [
            self.flat_t_shirt(world=world),
            next(
                s
                for s in world.get_semantic_annotations_by_type(TShirt)
                if s.root.name.name == "next_t_shirt"
            ),
        ]

        def build(context: StatechartContext) -> Statechart:
            """:return: The statechart of getting ready once and of every cycle."""
            [arm] = world.get_semantic_annotations_by_type(HSRB)[0].all_arms
            statechart = Statechart(context=context)
            steps = self.get_ready(world=world, arm=arm)
            for number, t_shirt in zip(range(1, self.shirts_to_fold + 1), shirts):
                steps += self.cycle(
                    world=world, arm=arm, t_shirt=t_shirt, number=number
                )
            statechart.add_node(node=Sequence(nodes=steps))
            return statechart

        try:
            self.execute_statechart(world, build)
        finally:
            for name, seen in self.seen.items():
                cv2.imwrite(
                    str(self.output / f"{name}_keypoints.png"),
                    cv2.cvtColor(
                        self.drawn_keypoints(seen=seen, title=name), cv2.COLOR_RGB2BGR
                    ),
                )
        starts = self.log["phase_start_seconds"]
        self.log["cycle"] = [
            next(at for phase, at in starts.items() if phase.startswith("1. ")),
            next(at for phase, at in starts.items() if phase.startswith("1. done")),
        ]
        self.log["cycle_seconds"] = round(
            self.log["cycle"][1] - self.log["cycle"][0], 2
        )
        self.finish(wall=wall)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    topdown.configure(576, 432)
    topdown.decode = topdown22.decode_dark
    settings = json.loads(os.environ.get("SETTINGS", "{}"))
    demo = FastFoldingDemonstration(
        headless=True,
        output=out,
        mode="fold",
        subdivisions=0,
        self_collision=True,
        **settings,
    )
    cost = measured.install(demo)
    try:
        demo.run()
    finally:
        np.save(out / "joints.npy", np.array(cost.joints))
        (out / "log.json").write_text(json.dumps(demo.log, indent=1, default=str))
    start, end = demo.log["cycle"]
    summary = cost.summary(start=start, end=end)
    summary["waits"] = cost.waits
    (out / "cost.json").write_text(json.dumps(summary, indent=1))
    print("COST", json.dumps(summary))
