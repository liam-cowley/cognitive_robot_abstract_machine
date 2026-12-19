"""
The HSR performs the RoboCup@Home Doing Laundry challenge in MuJoCo: it enters the
living room, folds the T-shirt lying flat on the folding table, opens the washing
machine, takes a T-shirt out of the laundry basket and lays it on the folding table,
ready to be folded. Run it from this folder::

    python doing_laundry_challenge.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import json

import cv2
from enum import Enum
import mujoco
import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PlanExecutor
from coraplex.robot_plans.actions.composite.folding import (
    FoldingStyle,
    FoldStage,
    SleevesInSideOver,
)
from coraplex.robot_plans.actions.core.pick_up import GraspingAction
from coraplex.robot_plans.actions.core.navigation import (
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    MoveTorsoAction,
    ParkArmsAction,
    SetGripperAction,
)
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.node import StatechartNode, SucceedsOnObservingTrue
from cramph.statechart import Statechart
from demo import (
    CrumpledTShirt,
    Crumpling,
    GraspWeldingPlanExecutor,
    LaundryBasketDemonstration,
    SceneBody,
)
from krrood.patterns.called_positionally import called_positionally
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Point3,
    Pose,
    Pose2D,
)
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.datastructures.definitions import GripperState, TorsoState
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Table,
    TShirt,
    TShirtLandmark,
    TShirtLandmarkPosition,
    WashingMachine,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.cloth import ClothSheet, GarmentFile
from semantic_digital_twin.world_description.geometry import Box, Color, Mesh, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from washing_machine_demo import WashingMachineDoorOpening

# %% locating the landmarks of the T-shirt lying flat


@dataclass(kw_only=True)
class TShirtLandmarkLayout:
    """
    Where the landmarks of :attr:`GarmentFile.T_SHIRT` lie as its file lays it out, read
    from ``t_shirt_landmarks.json``: the corners of its outline seen from above, in
    metres, in the frame of the file.
    """

    positions: dict[TShirtLandmark, tuple[float, float]]
    """
    The x and y of each landmark in the frame of the file.
    """

    @classmethod
    def from_json(cls, *, path: Path) -> Self:
        """
        :param path: The file holding the x and y of each landmark by its name.
        :return: The layout the file describes.
        """
        return cls(
            positions={
                TShirtLandmark(landmark): tuple(position)
                for landmark, position in json.loads(path.read_text()).items()
            }
        )

    def landmark_vertices(
        self, *, garment_P_vertices: NDArray[np.float64], scale: float
    ) -> dict[TShirtLandmark, int]:
        """
        :param garment_P_vertices: The T-shirt's vertices as its file lays it out, one
            row of x, y and z each, in the frame of the file.
        :param scale: How large the T-shirt is relative to its file.
        :return: The vertex nearest each landmark, seen from above.
        """
        return {
            landmark: int(
                np.argmin(
                    np.linalg.norm(
                        garment_P_vertices[:, :2] - scale * np.array(position),
                        axis=1,
                    )
                )
            )
            for landmark, position in self.positions.items()
        }


# %% scoring the run


class FoldingScoreBand(Enum):
    """
    The share of a folding's points the rulebook's folding examples award, by how the
    folded garment looks (RoboCup@Home rulebook, appendix *Doing Laundry: Folding Score
    Examples*).
    """

    UNFOLDED = 0.0
    MISALIGNED_OR_BUNCHED = 0.375
    BASIC = 0.5
    MOSTLY_ALIGNED = 0.75
    NEAT = 1.0


@dataclass(kw_only=True)
class FoldMeasurement:
    """
    How a garment folded on a table looks from above, measured on its simulated cloth.
    """

    footprint_area_ratio: float
    """
    The area the folded garment covers seen from above, relative to the area it covered
    lying flat.
    """

    rectangularity: float
    """
    The area the folded garment covers seen from above, relative to the smallest
    rectangle around it: 1 for a rectangle.
    """

    height: float
    """
    How high above the table the folded garment's top lies, in metres.
    """


@dataclass(kw_only=True)
class FoldScoring:
    """
    Estimates the band of the rulebook's folding examples a fold falls in from its
    :class:`FoldMeasurement`: the examples are judged by eye, these thresholds stand in
    for that judgement.
    """

    pixels_per_metre: float = 500.0
    """
    How finely the garment's top view is drawn to measure what it covers.
    """

    largest_folded_area_ratio: float = 0.8
    """
    The largest :attr:`FoldMeasurement.footprint_area_ratio` a folded garment has.
    """

    neat_rectangularity: float = 0.9
    """
    The least rectangularity of a neat fold.
    """

    aligned_rectangularity: float = 0.8
    """
    The least rectangularity of a fold whose edges are mostly aligned.
    """

    basic_rectangularity: float = 0.7
    """
    The least rectangularity of an acceptable fold.
    """

    flat_height_per_layer: float = 0.012
    """
    How high a flat fold stacks per layer of the garment, in metres; higher is bunched.
    """

    layers: int = 4
    """
    How many layers of cloth a finished fold stacks: two layers of the garment folded
    over once.
    """

    def measure(
        self,
        *,
        flat: NDArray[np.float64],
        folded: NDArray[np.float64],
        faces: NDArray[np.int64],
        table_height: float,
    ) -> FoldMeasurement:
        """
        :param flat: The garment's vertices lying flat, one row of x, y and z each.
        :param folded: The same vertices folded.
        :param faces: The garment's triangles, as rows of three vertex indices.
        :param table_height: The height of the table's top, in metres.
        :return: How the folded garment looks from above.
        """
        folded_top_view = self.top_view(vertices=folded, faces=faces)
        contours, _ = cv2.findContours(
            folded_top_view, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        _, (width, length), _ = cv2.minAreaRect(np.concatenate(contours))
        outlined = sum(cv2.contourArea(contour) for contour in contours)
        return FoldMeasurement(
            footprint_area_ratio=np.count_nonzero(folded_top_view)
            / np.count_nonzero(self.top_view(vertices=flat, faces=faces)),
            rectangularity=outlined / max(width * length, 1.0),
            height=float(folded[:, 2].max() - table_height),
        )

    def top_view(
        self, *, vertices: NDArray[np.float64], faces: NDArray[np.int64]
    ) -> NDArray[np.uint8]:
        """
        :param vertices: A garment's vertices.
        :param faces: Its triangles.
        :return: An image of what the garment covers seen from above.
        """
        pixels = np.rint(
            (vertices[:, :2] - vertices[:, :2].min(axis=0)) * self.pixels_per_metre
        ).astype(np.int32)
        width, height = pixels.max(axis=0) + 2
        top_view = np.zeros((height, width), dtype=np.uint8)
        for triangle in pixels[faces]:
            cv2.fillConvexPoly(top_view, triangle, 255)
        return top_view

    def band(self, *, measurement: FoldMeasurement) -> FoldingScoreBand:
        """
        :param measurement: How the folded garment looks.
        :return: The band of the rulebook's folding examples the fold falls in.
        """
        if measurement.footprint_area_ratio > self.largest_folded_area_ratio:
            return FoldingScoreBand.UNFOLDED
        flat = measurement.height <= self.layers * self.flat_height_per_layer
        if flat and measurement.rectangularity >= self.neat_rectangularity:
            return FoldingScoreBand.NEAT
        if measurement.rectangularity >= self.aligned_rectangularity:
            return FoldingScoreBand.MOSTLY_ALIGNED
        if measurement.rectangularity >= self.basic_rectangularity:
            return FoldingScoreBand.BASIC
        return FoldingScoreBand.MISALIGNED_OR_BUNCHED


@dataclass(kw_only=True)
class DoingLaundryScoreSheet:
    """
    The points the Doing Laundry score sheet awards for what the challenge's run
    achieves (RoboCup@Home rulebook, *Doing Laundry Challenge*).
    """

    folding_the_flattened_t_shirt: int = 600
    """
    The points for folding the T-shirt lying flat on the table, scaled by how well.
    """

    preparing_an_additional_piece: int = 100
    """
    The points for laying another piece on the table, with room around it to fold it.
    """

    opening_the_washing_machine_door: int = 300
    """
    The points for opening the washing machine's door.
    """

    removing_clothes_from_the_washing_machine: int = 300
    """
    The points for taking clothes out of the washing machine.
    """

    time_limit: float = 420.0
    """
    How long the challenge lasts, in seconds.
    """


@dataclass(kw_only=True)
class DoingLaundryOutcome:
    """
    What a run of the challenge achieved, read off the simulated world when it ends.
    """

    fold: FoldMeasurement
    """
    How the T-shirt that lay flat on the folding table looks folded.
    """

    fold_band: FoldingScoreBand
    """
    The band of the rulebook's folding examples the fold falls in.
    """

    door_angle: float
    """
    How far the washing machine's door stands open, in radians.
    """

    door_opened: bool
    """
    Whether the washing machine's door stands open.
    """

    t_shirt_taken_out: bool
    """
    Whether the T-shirt that lay in the washing machine lies outside it, off the floor.
    """

    t_shirt_on_folding_table: bool
    """
    Whether the T-shirt taken out of the washing machine lies on the folding table.
    """

    additional_piece_prepared: bool
    """
    Whether that T-shirt lies on the folding table, the folded T-shirt clear of the room
    it needs to be folded.
    """

    duration: float
    """
    How long the run took, in simulated seconds.
    """

    def points(self, *, score_sheet: DoingLaundryScoreSheet) -> float:
        """
        :param score_sheet: The points each achievement is worth.
        :return: The points the run scores, or none if it ran over the time limit.
        """
        if self.duration > score_sheet.time_limit:
            return 0.0
        return (
            self.fold_band.value * score_sheet.folding_the_flattened_t_shirt
            + score_sheet.preparing_an_additional_piece * self.additional_piece_prepared
            + score_sheet.opening_the_washing_machine_door * self.door_opened
            + score_sheet.removing_clothes_from_the_washing_machine
            * self.t_shirt_taken_out
        )


# %% standing at the folding table


class FoldingTableEdge(Enum):
    """
    The edges of the folding table the robot stands at, by the direction pointing out of
    the table across them, in the table's frame.
    """

    POSITIVE_X_END = (1, 0)
    NEGATIVE_X_END = (-1, 0)
    POSITIVE_Y_SIDE = (0, 1)
    NEGATIVE_Y_SIDE = (0, -1)

    @property
    def outward(self) -> NDArray[np.float64]:
        """
        The direction pointing out of the table across the edge, in the table's frame.
        """
        return np.array(self.value, dtype=float)


# %% holding cloth in a simulated run


@dataclass(eq=False, repr=False, kw_only=True)
class PinClothToGripper(SucceedsOnObservingTrue, StatechartNode):
    """
    Statechart node that pins the vertices of a cloth around the point a closed gripper
    pinches to its tool frame in a running physics simulation, as the fingers alone do
    not hold the simulated cloth; opening the gripper in a
    :class:`~demo.GraspWeldingPlanExecutor` lets go of it.
    """

    simulation: MujocoSim
    """
    The running simulation the cloth is pinned in.
    """

    cloth: ClothSheet
    """
    The cloth pinched.
    """

    arm: Arm
    """
    The arm whose gripper pinches the cloth.
    """

    pinch_radius: float
    """
    How far from the point the gripper pinches a vertex of the cloth may lie to be held,
    in metres.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        :meth:`StatechartNode.on_tick`, pinning the cloth and observing
        true.
        """
        end_effector = self.arm.end_effector
        self.simulation.pin_cloth(
            cloth=self.cloth,
            body=end_effector.tool_frame,
            centre=end_effector.tool_P_grasp_when_closed,
            radius=self.pinch_radius,
        )
        return ObservationStateValue.TRUE


# %% the challenge


@dataclass(kw_only=True)
class DoingLaundryChallengeDemonstration(LaundryBasketDemonstration):
    """
    The Doing Laundry challenge of the RoboCup@Home rulebook (draft for RoboCup 2027) in
    the kitchen environment: a T-shirt lies flat on a folding table near the washing
    machine, whose door is closed but for a crack, and the laundry basket stands in
    front of the machine. The robot folds the T-shirt with one hand, see
    :meth:`build_fold_move`, opens the washing machine, see
    :class:`WashingMachineDoorOpening`, and lays a T-shirt from the basket onto the
    folding table, clear of the folded one.

    The simulation stands in for perception: the landmarks of the T-shirt on the table
    are read off its simulated cloth, and the T-shirts in the basket are rigid stand-ins
    held by welds, see :class:`~demo.LaundryBasketDemonstration`.
    """

    executor_type: type[PlanExecutor] = GraspWeldingPlanExecutor
    """
    Simulates the plan in MuJoCo, holding what the hand closes on.
    """

    headless: bool = True
    """
    Steps the physics without a viewer.
    """

    folding_table_pose: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=2.4, y=2.6
        )
    )
    """
    Where the middle of the folding table's footprint stands, its long side along its
    x-axis: in the middle of the living room, far enough from the washing machine that
    the robot backs away from it as it swings the door open, with a way around the
    table between it and the wall and between it and the sofa.
    """

    washing_machine_T_basket: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=-0.66, y=0.82, yaw=math.pi
        )
    )
    """
    Where the middle of the basket's underside stands relative to the washing machine:

    beside it, in front of the desk, out of the way to the folding table.
    """

    folding_table_scale: Scale = field(default_factory=lambda: Scale(1.4, 0.56, 0.75))
    """
    The length, width and height of the folding table, in metres: as wide as the T-shirt
    is long, so the robot reaches its neckline and sleeves from one long side and its
    hem from the other.
    """

    t_shirt_scale: float = 0.7
    """
    How large the T-shirt on the folding table is relative to
    :attr:`GarmentFile.T_SHIRT`: a small adult's T-shirt.
    """

    t_shirt_mass: float = 0.2
    """
    The mass of the T-shirt on the folding table, in kilograms.
    """

    t_shirt_clearance_from_table_edges: float = 0.015
    """
    How far the outline of the T-shirt lying flat on the folding table stays in from the
    table's edges, in metres.
    """

    t_shirt_lift_above_table: float = 0.002
    """
    How far above the folding table the T-shirt is laid out flat, in metres, so that it
    settles onto the table rather than starting inside it.
    """

    folding_style: FoldingStyle = field(default_factory=SleevesInSideOver)
    """
    How the T-shirt on the folding table is folded, one move after another, as the HSR
    has one hand: every move runs along the table, near one of its long sides.
    """

    t_shirt_landmark_layout: TShirtLandmarkLayout = field(
        default_factory=lambda: TShirtLandmarkLayout.from_json(
            path=Path(__file__).with_name("t_shirt_landmarks.json")
        )
    )
    """
    Where the landmarks of the T-shirt on the folding table lie as its file lays it out.
    """

    pinch_radius: float = 0.05
    """
    How far from where the hand pinches a vertex of the cloth may lie to be held, in
    metres: more than :attr:`pinch_height` and :attr:`hand_position_tolerance`
    together, so the pinch holds the cloth wherever the hand stops, all its layers.
    """

    pinch_height: float = 0.02
    """
    How far above the top of the cloth the hand pinches, in metres: high enough that its
    tilted fingers stay clear of the table.
    """

    approach_height: float = 0.1
    """
    How far above a point of the cloth the hand comes before it lowers onto it or after
    it let go, in metres.
    """

    carrying_height_per_fold_distance: float = 0.3
    """
    How high above the table the hand carries the pinched cloth halfway along a fold
    move, per metre the move carries it.
    """

    reaching_distance: float = 0.27
    """
    How far out from an edge of the folding table the robot's base centre stands to
    reach across it, in metres: the HSR's base reaches 0.23 m from its centre.
    """

    table_arrival_threshold: float = 0.02
    """
    How far the base may stop from where it stands at the folding table, in metres and
    in radians, to count as arrived.
    """

    arm_reach: float = 0.58
    """
    How far from its base centre the robot pinches the cloth on the table, in metres:

    the HSR's hand reaches 0.61 m at table height and 0.54 m 25 cm above it when it
    points down by :attr:`pinch_pitch`, but only 0.51 m pointing straight down.
    """

    pinching_distance: float = 0.5
    """
    How far from its base centre the robot pinches the cloth where it can
    stand back that far, in metres: closer, the hand pointing down by
    :attr:`pinch_pitch` runs into the limits of the HSR's wrist.
    """

    hand_position_tolerance: float = 0.02
    """
    How far the hand may stop from where it pinches or lays down the cloth, in metres:

    the cloth is pinned wherever the hand stops, see
    :attr:`pinch_radius`.
    """

    hand_orientation_tolerance: float = 0.1
    """
    How far the hand may stop turned from how it pinches or lays down the cloth, in
    radians.
    """

    pinch_pitch: float = math.radians(60)
    """
    How steeply the hand points down when it pinches, tilted away from the base.
    """

    door_opening: WashingMachineDoorOpening = field(
        default_factory=WashingMachineDoorOpening
    )
    """
    How the robot opens the washing machine.
    """

    drop_height: float = 0.2
    """
    How high above the folding table the hand lets go of the T-shirt taken out of the
    washing machine, in metres: low enough for the T-shirt hanging from it to drop
    only a few centimetres.
    """

    hand_rise_after_release: float = 0.05
    """
    How far the hand rises after letting go of the T-shirt on the folding table, in
    metres, its fingers clear of the T-shirt.
    """

    table_leaving_distance: float = 0.2
    """
    How far the robot backs away from the folding table after laying the T-shirt on
    it, before the arm parks, in metres, so parking does not sweep the T-shirt off.
    """

    washing_machine_collision_avoidance: bool = False
    """
    Whether the robot keeps clear of collisions while it opens the washing machine and
    takes the T-shirt out of it, in place of :attr:`collision_avoidance`, which holds
    while it folds.
    """

    door_crack_angle: float = 0.2
    """
    How far the door of the washing machine stands open when the run starts, in
    radians: wide enough for a finger to fit behind the door at its grip recess.
    """

    drum_floor_height: float = 0.34
    """
    How high above the washing machine's underside the bottom of its drum lies, in
    metres: level with the lower edge of its door opening.
    """

    drum_T_washed_t_shirt: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(x=-0.12)
    )
    """
    Where the middle of the underside of the T-shirt in the washing machine lies,
    relative to the bottom of the drum below the washing machine's origin: behind the
    door.
    """

    washed_t_shirt_crumpling: Crumpling = field(
        default_factory=lambda: Crumpling(seed=11, largest_extent=0.22)
    )
    """
    How the T-shirt in the washing machine is crumpled up: small enough to lie behind
    the door opening.
    """

    washing_machine_wall_thickness: float = 0.02
    """
    How thick the walls of the washing machine's casing are, in metres, at most.
    """

    drum_reaching_pitch: float = math.radians(30)
    """
    How steeply the hand points down when it reaches through the door opening into the
    drum.
    """

    drum_standing_distance: float = 0.85
    """
    How far in front of the washing machine's origin the robot's base centre stands to
    reach into the drum, in metres.
    """

    drum_standing_shift_from_hinge: float = 0.15
    """
    How far to the side of the door opening the robot's base centre stands to reach into
    the drum, away from the door's hinge, in metres: clear of the open door.
    """

    drum_retreat_distance: float = 0.3
    """
    How far the hand draws back along its approach out of the drum with the T-shirt, in
    metres.
    """

    landmark_vertices: dict[TShirtLandmark, int] = field(
        init=False, default_factory=dict
    )
    """
    The vertex of the cloth of the T-shirt on the folding table at each of its
    landmarks.
    """

    fold_scoring: FoldScoring = field(default_factory=FoldScoring)
    """
    Estimates how well the T-shirt on the folding table ends up folded.
    """

    score_sheet: DoingLaundryScoreSheet = field(default_factory=DoingLaundryScoreSheet)
    """
    The points the challenge awards.
    """

    least_open_door_angle: float = math.radians(45)
    """
    How far the washing machine's door has to stand open to count as opened, in radians.
    """

    floor_clearance: float = 0.05
    """
    How far above the floor the T-shirt taken out of the washing machine has to stay to
    count as off the floor, in metres.
    """

    outcome: DoingLaundryOutcome | None = field(init=False, default=None)
    """
    What the run achieved, once it has ended.
    """

    def __post_init__(self) -> None:
        """
        Add the T-shirt in the washing machine to :attr:`t_shirts`, placed relative to
        the basket as they are.
        """
        self.t_shirts = [
            *self.t_shirts,
            CrumpledTShirt(
                name=SceneBody.WASHED_T_SHIRT,
                basket_T_t_shirt=self.basket_pose.inverse()
                @ self.drum_pose
                @ self.drum_T_washed_t_shirt,
                crumpling=self.washed_t_shirt_crumpling,
                color=Color.GREEN(),
            ),
        ]

    # %% the scene

    @property
    def basket_pose(self) -> HomogeneousTransformationMatrix:
        """
        :return: Where the middle of the basket's underside stands, see
            :attr:`washing_machine_T_basket`.
        """
        return self.washing_machine_pose @ self.washing_machine_T_basket

    @called_positionally
    def populate_scene(self, world: World) -> None:
        """
        :meth:`LaundryBasketDemonstration.populate_scene`, cracking the door
        of the washing machine open by :attr:`door_crack_angle`, giving the
        washing machine the bottom of a drum, see :meth:`add_drum_floor`, and
        putting the folding table with the T-shirt lying flat on it in the
        living room.
        """
        super().populate_scene(world)
        [washing_machine] = world.get_semantic_annotations_by_type(WashingMachine)
        [door] = washing_machine.doors
        door.root.parent_connection.position = self.door_crack_angle
        self.add_drum_floor(world=world, washing_machine=washing_machine)
        with world.modify_world():
            Table.create_with_new_body_in_world(
                name=SceneBody.FOLDING_TABLE.value,
                world=world,
                world_root_T_self=self.folding_table_pose
                @ HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=self.folding_table_scale.z / 2
                ),
                scale=self.folding_table_scale,
            )
        t_shirt = TShirt(
            root=BodySpecification(name=SceneBody.FLAT_T_SHIRT.value).spawn(
                world, parent_T_self=self.flat_t_shirt_pose
            )
        )
        with world.modify_world():
            world.add_semantic_annotation(t_shirt)
            t_shirt.add_simulator_property(
                ClothSheet(
                    name=SceneBody.FLAT_T_SHIRT.value,
                    surface=Mesh(
                        filename=str(GarmentFile.T_SHIRT.path),
                        origin=self.flat_t_shirt_pose,
                        scale=Scale(
                            self.t_shirt_scale, self.t_shirt_scale, self.t_shirt_scale
                        ),
                    ),
                    mass=self.t_shirt_mass,
                    fabric=t_shirt.fabric,
                )
            )

    def add_drum_floor(self, *, world: World, washing_machine: WashingMachine) -> None:
        """
        Fill the washing machine's casing below :attr:`drum_floor_height`, so that the
        laundry in it lies level with the lower edge of the door opening, as in a drum.

        :param world: The world of the challenge.
        :param washing_machine: The washing machine, its casing hollow.
        """
        casing = washing_machine.root.collision.as_bounding_box_collection_in_frame(
            washing_machine.root
        ).bounding_box()
        wall_thickness = self.washing_machine_wall_thickness
        drum_floor = Box(
            scale=Scale(
                casing.max_x - casing.min_x - 2 * wall_thickness,
                casing.max_y - casing.min_y - 2 * wall_thickness,
                self.drum_floor_height - casing.min_z - wall_thickness,
            ),
            color=Color.WHITE(),
        )
        BodySpecification(
            name=SceneBody.DRUM_FLOOR.value, shapes=ShapeCollection([drum_floor])
        ).spawn(
            world,
            parent=washing_machine.root,
            parent_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
                x=(casing.min_x + casing.max_x) / 2,
                y=(casing.min_y + casing.max_y) / 2,
                z=(self.drum_floor_height + casing.min_z + wall_thickness) / 2,
            ),
        )

    @property
    def drum_pose(self) -> HomogeneousTransformationMatrix:
        """
        :return: Where the bottom of the washing machine's drum lies below the washing
            machine's origin, oriented like the washing machine.
        """
        return self.washing_machine_pose @ HomogeneousTransformationMatrix.from_xyz_rpy(
            z=self.drum_floor_height
        )

    @cached_property
    def t_shirt_bounds(self) -> NDArray[np.float64]:
        """
        :return: The lowest and the highest x, y and z of the T-shirt on the folding
            table in the frame of its file, scaled by :attr:`t_shirt_scale`.
        """
        return (
            Mesh(filename=str(GarmentFile.T_SHIRT.path)).mesh.bounds
            * self.t_shirt_scale
        )

    @property
    def flat_t_shirt_pose(self) -> HomogeneousTransformationMatrix:
        """
        Where the T-shirt's file lays out the T-shirt lying flat on the folding table,
        across it: its neckline along the table's long side at positive y, its hem along
        the other, its sleeves spread along the table from its end at negative x, each
        :attr:`t_shirt_clearance_from_table_edges` in from the edge.
        """
        (neck_x, _, _), (_, sleeve_y, _) = self.t_shirt_bounds
        return self.folding_table_pose @ HomogeneousTransformationMatrix.from_xyz_rpy(
            x=-self.folding_table_scale.x / 2
            + self.t_shirt_clearance_from_table_edges
            + sleeve_y,
            y=self.folding_table_scale.y / 2
            - self.t_shirt_clearance_from_table_edges
            + neck_x,
            z=self.folding_table_scale.z + self.t_shirt_lift_above_table,
            yaw=-math.pi / 2,
        )

    @called_positionally
    def build_simulation(self, world: World) -> MujocoSim:
        """
        :meth:`LaundryBasketDemonstration.build_simulation`, integrating
        implicitly with the conjugate gradient solver, which keeps the cloth
        stable.
        """
        return MujocoSim(
            world=world,
            headless=self.headless,
            cone=self.friction_cone,
            impratio=self.impedance_ratio,
            noslip_iterations=self.no_slip_iterations,
            integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
            solver=mujoco.mjtSolver.mjSOL_CG,
        )

    def acquire_world(self) -> World:
        """
        :meth:`LaundryBasketDemonstration.acquire_world`, with the hand, on
        which it pinches the cloth, and the base, which stands up to the edge
        to reach across it, allowed to touch the folding table, and the arm and
        the base allowed to touch the washing machine, behind whose door the
        arm reaches to open it and into whose drum it reaches, and the T-shirt
        in it.
        """
        world = super().acquire_world()
        [robot] = world.get_semantic_annotations_by_type(HSRB)
        [arm] = robot.all_arms
        [washing_machine] = world.get_semantic_annotations_by_type(WashingMachine)
        with world.modify_world():
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=[
                        *arm.end_effector.bodies_with_collision,
                        *robot.base_bodies,
                    ],
                    body_group_b=self.folding_table(world=world).bodies_with_collision,
                )
            )
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=[*arm.bodies_with_collision, *robot.base_bodies],
                    body_group_b=[
                        *washing_machine.bodies_with_collision,
                        world.get_body_by_name(SceneBody.WASHED_T_SHIRT.value),
                    ],
                )
            )
        return world

    def folding_table(self, *, world: World) -> Table:
        """
        :param world: The world of the challenge.
        :return: The folding table.
        """
        [table] = [
            table
            for table in world.get_semantic_annotations_by_type(Table)
            if table.root.name.name == SceneBody.FOLDING_TABLE
        ]
        return table

    def flat_t_shirt(self, *, world: World) -> TShirt:
        """
        :param world: The world of the challenge.
        :return: The T-shirt lying flat on the folding table when the run starts.
        """
        [t_shirt] = [
            t_shirt
            for t_shirt in world.get_semantic_annotations_by_type(TShirt)
            if t_shirt.root.name.name == SceneBody.FLAT_T_SHIRT
        ]
        return t_shirt

    # %% the plan

    @called_positionally
    def perform_plan(self, world: World) -> None:
        """
        Fold the T-shirt lying flat on the folding table, then open the washing machine,
        take the T-shirt out of it and lay it on the folding table, and record the
        :attr:`outcome`.

        .. note:: :attr:`collision_avoidance` takes the value of
            :attr:`washing_machine_collision_avoidance` once the T-shirt is folded.
        """
        start = self.simulation.simulator.current_simulation_time
        self.fold_flat_t_shirt(world=world)
        self.collision_avoidance = self.washing_machine_collision_avoidance
        self.execute_statechart(world, self.build_door_opening)
        self.execute_statechart(world, self.build_washed_t_shirt_to_table)
        self.outcome = self.assess_outcome(
            world=world,
            duration=self.simulation.simulator.current_simulation_time - start,
        )

    def fold_flat_t_shirt(self, *, world: World) -> None:
        """
        Find the T-shirt's landmarks on its cloth and fold it stage by stage, see
        :meth:`fold_stage`.

        :param world: The world the T-shirt lies in.
        """
        t_shirt = self.flat_t_shirt(world=world)
        world_P_vertices = np.asarray(
            t_shirt.get_simulator_property_of_type(ClothSheet).starting_surface.vertices
        )
        self.landmark_vertices = self.t_shirt_landmark_layout.landmark_vertices(
            garment_P_vertices=(
                np.c_[world_P_vertices, np.ones(len(world_P_vertices))]
                @ self.flat_t_shirt_pose.inverse().to_np().T
            )[:, :3],
            scale=self.t_shirt_scale,
        )
        for stage in self.folding_style.stages:
            self.fold_stage(world=world, t_shirt=t_shirt, stage=stage)

    def fold_stage(self, *, world: World, t_shirt: TShirt, stage: FoldStage) -> None:
        """
        Make the moves of a stage one after another, see :meth:`build_fold_move`: each
        lays its landmark where the stage's landmarks put it when the stage begins,
        grasping it where it lies when the move begins, unless an earlier move carried
        it within :attr:`pinch_radius` of there.

        :param world: The world the T-shirt lies in.
        :param t_shirt: The T-shirt on the folding table.
        :param stage: The stage to fold.
        """
        self.observe_landmarks(t_shirt=t_shirt)
        targets = [
            self.raised_to_table_top(point=move.target(t_shirt=t_shirt))
            for move in stage.moves
        ]
        for move, target in zip(stage.moves, targets):
            self.observe_landmarks(t_shirt=t_shirt)
            grasped = self.raised_to_table_top(
                point=move.grasped.world_position(t_shirt=t_shirt)
            )
            if float(grasped.euclidean_distance(target)) <= self.pinch_radius:
                continue
            self.execute_statechart(
                world,
                lambda context: self.build_fold_move(
                    context=context,
                    t_shirt=t_shirt,
                    grasped=grasped,
                    target=target,
                ),
            )

    def raised_to_table_top(self, *, point: Point3) -> Point3:
        """
        :param point: A point on the T-shirt lying on the folding table.
        :return: The point, raised to the folding table's top if the cloth sank below
            it.
        """
        return Point3(
            point.x,
            point.y,
            max(float(point.z), self.folding_table_scale.z),
            reference_frame=point.reference_frame,
        )

    def assess_outcome(self, *, world: World, duration: float) -> DoingLaundryOutcome:
        """
        :param world: The world of the challenge, as the run left it.
        :param duration: How long the run took, in simulated seconds.
        :return: What the run achieved.
        """
        cloth = self.flat_t_shirt(world=world).get_simulator_property_of_type(
            ClothSheet
        )
        flat_surface = cloth.starting_surface
        folded = self.simulation.cloth_vertex_positions(cloth=cloth)
        fold = self.fold_scoring.measure(
            flat=np.asarray(flat_surface.vertices),
            folded=folded,
            faces=np.asarray(flat_surface.faces),
            table_height=self.folding_table_scale.z,
        )
        [washing_machine] = world.get_semantic_annotations_by_type(WashingMachine)
        [door] = washing_machine.doors
        door_angle = float(door.root.parent_connection.position)
        [washed_surface] = world.get_body_by_name(
            SceneBody.WASHED_T_SHIRT.value
        ).visual.shapes
        washed_vertices = washed_surface.mesh_in_frame(world.root).vertices
        washed_middle = Point3(
            *washed_vertices.mean(axis=0), reference_frame=world.root
        )
        casing = washing_machine.root.collision.as_bounding_box_collection_in_frame(
            world.root
        ).bounding_box()
        on_folding_table = self.lies_on_folding_table(point=washed_middle)
        return DoingLaundryOutcome(
            fold=fold,
            fold_band=self.fold_scoring.band(measurement=fold),
            door_angle=door_angle,
            door_opened=door_angle >= self.least_open_door_angle,
            t_shirt_taken_out=not casing.contains(washed_middle)
            and washed_vertices[:, 2].min() > self.floor_clearance,
            t_shirt_on_folding_table=on_folding_table,
            additional_piece_prepared=on_folding_table
            and self.leaves_room_to_fold(
                point=washed_middle, folded=[Point3(*v) for v in folded]
            ),
            duration=duration,
        )

    def lies_on_folding_table(self, *, point: Point3) -> bool:
        """
        :param point: A point in the world.
        :return: Whether the point lies above the folding table's top.
        """
        [table_P_point] = self.table_positions(points=[point])
        return bool(
            np.all(
                np.abs(table_P_point)
                <= [self.folding_table_scale.x / 2, self.folding_table_scale.y / 2]
            )
            and float(point.z) >= self.folding_table_scale.z
        )

    def leaves_room_to_fold(self, *, point: Point3, folded: list[Point3]) -> bool:
        """
        :param point: Where a garment lies on the folding table.
        :param folded: The vertices of the folded T-shirt.
        :return: Whether no vertex of the folded T-shirt lies within the length the
            T-shirt spans lying flat along the table, centred on `point`.
        """
        [table_P_point] = self.table_positions(points=[point])
        (_, sleeve_y_min, _), (_, sleeve_y_max, _) = self.t_shirt_bounds
        table_P_folded = self.table_positions(points=folded)
        return bool(
            np.all(
                np.abs(table_P_folded[:, 0] - table_P_point[0])
                > (sleeve_y_max - sleeve_y_min) / 2
            )
        )

    def observe_landmarks(self, *, t_shirt: TShirt) -> None:
        """
        Record on the T-shirt where its landmarks lie now, read off its simulated cloth,
        standing in for the T-shirt keypoint perception.

        :param t_shirt: The T-shirt on the folding table.
        """
        world = t_shirt._world
        positions = self.simulation.cloth_vertex_positions(
            cloth=t_shirt.get_simulator_property_of_type(ClothSheet)
        )
        with world.modify_world():
            t_shirt.update_landmark_positions(
                landmark_positions=[
                    TShirtLandmarkPosition(
                        landmark=landmark,
                        position=Point3(*positions[vertex], reference_frame=world.root),
                    )
                    for landmark, vertex in self.landmark_vertices.items()
                ]
            )

    def build_fold_move(
        self,
        *,
        context: StatechartContext,
        t_shirt: TShirt,
        grasped: Point3,
        target: Point3,
    ) -> Statechart:
        """
        :param context: The context the statechart runs in.
        :param t_shirt: The T-shirt on the folding table.
        :param grasped: Where the move pinches the T-shirt.
        :param target: Where the move lays the pinched point down.
        :return: A statechart standing where the robot reaches `grasped`, pinching the
            cloth there and lifting it, and laying it down on `target`: in an arc over
            the midway point from where it stands if it reaches `target` from there too,
            otherwise from where it reaches `target` at the same edge, stepping there
            with the cloth lifted. The robot stands at the edge
            :meth:`reaching_edge` gives for both points.
        """
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms
        world = context.world
        edge = self.reaching_edge(points=[grasped, target])
        shared_pose = self.reaching_pose(
            world=world, points=[grasped, target], edge=edge
        )
        if self.reaches(standing_pose=shared_pose, points=[grasped, target]):
            midway = Point3(
                *((grasped.to_np()[:3] + target.to_np()[:3]) / 2),
                reference_frame=world.root,
            )
            grasp_pose = target_pose = shared_pose
            carrying = [
                self.hand_above(
                    arm=arm,
                    pitch=self.pinch_pitch,
                    point=midway,
                    height=self.carrying_height_per_fold_distance
                    * float(grasped.euclidean_distance(target)),
                    standing_pose=shared_pose,
                )
            ]
        else:
            grasp_pose = self.reaching_pose(world=world, points=[grasped], edge=edge)
            target_pose = self.reaching_pose(world=world, points=[target], edge=edge)
            carrying = [
                self.hand_above(
                    arm=arm,
                    pitch=self.pinch_pitch,
                    point=grasped,
                    height=self.carrying_height_per_fold_distance
                    * float(grasped.euclidean_distance(target)),
                    standing_pose=grasp_pose,
                ),
                NavigateAction(
                    planar_goal_pose=target_pose, threshold=self.table_arrival_threshold
                ),
            ]
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=[arm]),
                    PathPlanningNavigateAction(
                        planar_goal_pose=grasp_pose,
                        threshold=self.table_arrival_threshold,
                    ),
                    SetGripperAction(
                        gripper_configuration=arm.end_effector.default_configuration(
                            GripperState.OPEN
                        )
                    ),
                    self.hand_above(
                        arm=arm,
                        pitch=self.pinch_pitch,
                        point=grasped,
                        height=self.approach_height,
                        standing_pose=grasp_pose,
                    ),
                    self.hand_above(
                        arm=arm,
                        pitch=self.pinch_pitch,
                        point=grasped,
                        height=self.pinch_height,
                        standing_pose=grasp_pose,
                    ),
                    SetGripperAction(
                        gripper_configuration=arm.end_effector.default_configuration(
                            GripperState.CLOSE
                        ),
                        tolerate_finger_stall=True,
                    ),
                    PinClothToGripper(
                        simulation=self.simulation,
                        cloth=t_shirt.get_simulator_property_of_type(ClothSheet),
                        arm=arm,
                        pinch_radius=self.pinch_radius,
                    ),
                    self.hand_above(
                        arm=arm,
                        pitch=self.pinch_pitch,
                        point=grasped,
                        height=self.approach_height,
                        standing_pose=grasp_pose,
                    ),
                    *carrying,
                    self.hand_above(
                        arm=arm,
                        pitch=self.pinch_pitch,
                        point=target,
                        height=self.approach_height,
                        standing_pose=target_pose,
                    ),
                    self.hand_above(
                        arm=arm,
                        pitch=self.pinch_pitch,
                        point=target,
                        height=self.pinch_height,
                        standing_pose=target_pose,
                    ),
                    SetGripperAction(
                        gripper_configuration=arm.end_effector.default_configuration(
                            GripperState.OPEN
                        )
                    ),
                    self.hand_above(
                        arm=arm,
                        pitch=self.pinch_pitch,
                        point=target,
                        height=self.approach_height,
                        standing_pose=target_pose,
                    ),
                ]
            )
        )
        return statechart

    def hand_above(
        self,
        *,
        arm: Arm,
        point: Point3,
        height: float,
        standing_pose: Pose2D,
        pitch: float,
    ) -> StatechartNode:
        """
        :param arm: The arm moving its hand.
        :param point: The point the hand comes above.
        :param height: How far above `point` the hand pinches, in metres.
        :param standing_pose: Where the robot's base stands.
        :param pitch: How steeply the hand points down.
        :return: A node moving the hand so it pinches `height` above `point`, pointing
            down by `pitch` and away from the base.
        """
        world_P_point = point.to_np()
        return MoveManipulatorAction(
            arm=arm,
            position_threshold=self.hand_position_tolerance,
            orientation_threshold=self.hand_orientation_tolerance,
            goal_pose=arm.end_effector.tool_frame_goal_for_grasp(
                Pose.from_xyz_rpy(
                    x=float(world_P_point[0]),
                    y=float(world_P_point[1]),
                    z=float(world_P_point[2]) + height,
                    pitch=pitch,
                    yaw=math.atan2(
                        float(world_P_point[1]) - float(standing_pose.y),
                        float(world_P_point[0]) - float(standing_pose.x),
                    ),
                    reference_frame=point.reference_frame,
                )
            ),
        )

    def table_positions(self, *, points: list[Point3]) -> NDArray[np.float64]:
        """
        :param points: Points in the world.
        :return: The x and y of each point in the folding table's frame.
        """
        table_T_world = self.folding_table_pose.inverse().to_np()
        return np.array([(table_T_world @ point.to_np())[:2] for point in points])

    def distance_from_edge(self, *, point: Point3, edge: FoldingTableEdge) -> float:
        """
        :param point: A point on the folding table.
        :param edge: An edge of the folding table.
        :return: How far the point lies in from `edge`, in metres.
        """
        [table_P_point] = self.table_positions(points=[point])
        return float(
            np.array([self.folding_table_scale.x / 2, self.folding_table_scale.y / 2])
            @ np.abs(edge.outward)
            - table_P_point @ edge.outward
        )

    def reaching_edge(self, *, points: list[Point3]) -> FoldingTableEdge:
        """
        :param points: Points on the folding table.
        :return: The long side of the folding table the farthest of the points lies
            nearest to.
        """
        return min(
            [FoldingTableEdge.POSITIVE_Y_SIDE, FoldingTableEdge.NEGATIVE_Y_SIDE],
            key=lambda edge: max(
                self.distance_from_edge(point=point, edge=edge) for point in points
            ),
        )

    def table_standing_position(
        self, *, points: list[Point3], edge: FoldingTableEdge
    ) -> NDArray[np.float64]:
        """
        :param points: Points on the folding table.
        :param edge: The edge the robot stands at.
        :return: Where the robot's base centre stands at `edge`, in the table's frame:
            across from the middle of the points, :attr:`pinching_distance` from it but
            at least :attr:`reaching_distance` out from the edge.
        """
        half_extents = np.array(
            [self.folding_table_scale.x / 2, self.folding_table_scale.y / 2]
        )
        along_edge = np.abs(edge.outward[::-1])
        table_P_middle = np.clip(
            self.table_positions(points=points).mean(axis=0),
            -half_extents,
            half_extents,
        )
        middle_distance_from_edge = (
            half_extents @ np.abs(edge.outward) - table_P_middle @ edge.outward
        )
        return (
            table_P_middle * along_edge
            + (
                half_extents @ np.abs(edge.outward)
                + max(
                    self.reaching_distance,
                    self.pinching_distance - middle_distance_from_edge,
                )
            )
            * edge.outward
        )

    def reaching_pose(
        self,
        *,
        world: World,
        points: list[Point3],
        edge: FoldingTableEdge,
        further_back: float = 0.0,
    ) -> Pose2D:
        """
        :param world: The world of the challenge.
        :param points: Points on the folding table.
        :param edge: The edge the robot stands at.
        :param further_back: How much further from `edge` the robot stands, in metres.
        :return: Where the robot's base stands to reach `points` from `edge`, see
            :meth:`table_standing_position`, facing the table.
        """
        table_P_base = self.table_standing_position(
            points=points, edge=edge
        ) + further_back * np.asarray(edge.outward)
        world_P_base = self.folding_table_pose.to_np() @ np.array([*table_P_base, 0, 1])
        table_yaw = math.atan2(
            self.folding_table_pose.to_np()[1, 0], self.folding_table_pose.to_np()[0, 0]
        )
        return Pose2D.from_xy_yaw(
            x=float(world_P_base[0]),
            y=float(world_P_base[1]),
            yaw=table_yaw + math.atan2(-edge.outward[1], -edge.outward[0]),
            reference_frame=world.root,
        )

    def reaches(self, *, standing_pose: Pose2D, points: list[Point3]) -> bool:
        """
        :param standing_pose: Where the robot's base stands.
        :param points: Points on the folding table.
        :return: Whether every point lies within :attr:`arm_reach` of the base's centre.
        """
        return all(
            math.hypot(
                float(point.to_np()[0]) - float(standing_pose.x),
                float(point.to_np()[1]) - float(standing_pose.y),
            )
            <= self.arm_reach
            for point in points
        )

    @called_positionally
    def build_door_opening(self, context: StatechartContext) -> Statechart:
        """
        :param context: The context the statechart runs in.
        :return: A statechart opening the washing machine, see
            :meth:`WashingMachineDoorOpening.build_door_opening`.
        """
        [washing_machine] = context.world.get_semantic_annotations_by_type(
            WashingMachine
        )
        statechart = Statechart(context=context)
        statechart.add_node(
            node=self.door_opening.build_door_opening(
                washing_machine=washing_machine,
                robot=context.require_extension(extension_type=RobotAccess).robot,
            )
        )
        return statechart

    @called_positionally
    def build_washed_t_shirt_to_table(self, context: StatechartContext) -> Statechart:
        """
        :param context: The context the statechart runs in.
        :return: A statechart taking the T-shirt out of the washing machine, see
            :meth:`build_drum_retrieval`, and laying it on the clear end of the folding
            table, away from the folded T-shirt, the hand rising by
            :attr:`hand_rise_after_release` and the robot backing away from the table
            by :attr:`table_leaving_distance` before the arm parks.
        """
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms
        world = context.world
        clear_spot = Point3(
            *(
                self.folding_table_pose
                @ HomogeneousTransformationMatrix.from_xyz_rpy(
                    x=self.folding_table_scale.x / 4,
                    z=self.folding_table_scale.z,
                )
            ).to_np()[:3, 3],
            reference_frame=world.root,
        )
        clear_spot_edge = self.reaching_edge(points=[clear_spot])
        clear_spot_pose = self.reaching_pose(
            world=world, points=[clear_spot], edge=clear_spot_edge
        )
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    *self.build_drum_retrieval(world=world, robot=robot, arm=arm),
                    PathPlanningNavigateAction(
                        planar_goal_pose=clear_spot_pose,
                        threshold=self.arrival_threshold,
                    ),
                    self.hand_above(
                        arm=arm,
                        pitch=self.pinch_pitch,
                        point=clear_spot,
                        height=self.drop_height,
                        standing_pose=clear_spot_pose,
                    ),
                    SetGripperAction(
                        gripper_configuration=arm.end_effector.default_configuration(
                            GripperState.OPEN
                        )
                    ),
                    self.hand_above(
                        arm=arm,
                        pitch=self.pinch_pitch,
                        point=clear_spot,
                        height=self.drop_height + self.hand_rise_after_release,
                        standing_pose=clear_spot_pose,
                    ),
                    NavigateAction(
                        planar_goal_pose=self.reaching_pose(
                            world=world,
                            points=[clear_spot],
                            edge=clear_spot_edge,
                            further_back=self.table_leaving_distance,
                        ),
                        threshold=self.arrival_threshold,
                    ),
                    ParkArmsAction(arms=[arm]),
                ]
            )
        )
        return statechart

    def build_drum_retrieval(
        self, *, world: World, robot: HSRB, arm: Arm
    ) -> list[StatechartNode]:
        """
        :param world: The world of the challenge, the washing machine's door open.
        :param robot: The robot.
        :param arm: The arm reaching into the drum.
        :return: The steps standing :attr:`drum_standing_distance` in front of the
            washing machine, shifted away from the door's hinge by
            :attr:`drum_standing_shift_from_hinge`, reaching through the door opening
            with the hand pointing down by :attr:`drum_reaching_pitch`, grasping the
            T-shirt in the drum by a pinch at its highest point and drawing it back out
            by :attr:`drum_retreat_distance`.
        """
        washed_t_shirt = world.get_body_by_name(SceneBody.WASHED_T_SHIRT.value)
        [surface] = washed_t_shirt.visual.shapes
        pinch = np.array(
            max(
                surface.mesh_in_frame(world.root).vertices.tolist(),
                key=lambda vertex: vertex[2],
            )
        )
        [washing_machine] = world.get_semantic_annotations_by_type(WashingMachine)
        [door] = washing_machine.doors
        washing_machine_P_hinge = world.transform(
            door.root.global_pose.position, washing_machine.root
        )
        standing_position = (
            self.washing_machine_pose
            @ HomogeneousTransformationMatrix.from_xyz_rpy(
                x=-self.drum_standing_distance,
                y=-math.copysign(
                    self.drum_standing_shift_from_hinge,
                    float(washing_machine_P_hinge.y),
                ),
            )
        ).to_np()[:2, 3]
        yaw = math.atan2(
            pinch[1] - standing_position[1], pinch[0] - standing_position[0]
        )
        standing_pose = Pose2D.from_xy_yaw(
            x=float(standing_position[0]),
            y=float(standing_position[1]),
            yaw=yaw,
            reference_frame=world.root,
        )
        approach = np.array(
            [
                math.cos(yaw) * math.cos(self.drum_reaching_pitch),
                math.sin(yaw) * math.cos(self.drum_reaching_pitch),
                -math.sin(self.drum_reaching_pitch),
            ]
        )
        [washed_t_shirt_annotation] = [
            t_shirt
            for t_shirt in world.get_semantic_annotations_by_type(TShirt)
            if t_shirt.root is washed_t_shirt
        ]
        pinch_grasp = washed_t_shirt_annotation.pinch_at(
            surface_pose=Pose.from_xyz_rpy(
                x=float(pinch[0]),
                y=float(pinch[1]),
                z=float(pinch[2]),
                pitch=self.drum_reaching_pitch,
                yaw=yaw,
                reference_frame=world.root,
            )
        )
        return [
            ParkArmsAction(arms=[arm]),
            MoveTorsoAction(torso_state=TorsoState.LOW),
            PathPlanningNavigateAction(
                planar_goal_pose=standing_pose, threshold=self.arrival_threshold
            ),
            SetGripperAction(
                gripper_configuration=arm.end_effector.default_configuration(
                    GripperState.OPEN
                )
            ),
            GraspingAction(
                grasp_candidate=pinch_grasp,
                arm=arm,
                approach_clearance=self.approach_clearance,
                tolerate_finger_stall=True,
            ),
            self.hand_above(
                arm=arm,
                point=Point3(
                    *(pinch - self.drum_retreat_distance * approach),
                    reference_frame=world.root,
                ),
                height=0.0,
                standing_pose=standing_pose,
                pitch=self.drum_reaching_pitch,
            ),
            ParkArmsAction(arms=[arm]),
            MoveTorsoAction(torso_state=TorsoState.HIGH),
        ]


# %% running it


def main(headless: bool = False) -> World:
    """
    Run the demonstration and print what it achieved and the points that earns.

    :param headless: Whether the physics steps without a viewer.
    :return: The world the challenge was performed in.
    """
    demonstration = DoingLaundryChallengeDemonstration(headless=headless)
    world = demonstration.run()
    print(demonstration.outcome)
    print(
        "points:",
        demonstration.outcome.points(score_sheet=demonstration.score_sheet),
    )
    return world


if __name__ == "__main__":
    main()
