"""
The HSR folds a T-shirt in MuJoCo, finding where to grasp with the round-6 T-shirt
keypoint model on its head camera's images:

1. The T-shirt lies spread out on the folding table, its neck hanging over the edge the
   robot stands at.
2. The robot finds the keypoints, pinches the neck middle and lays it on the middle of the
   hem (halfway between the two hem corners).
3. It finds the keypoints again, pinches the hem corner on its left, lifts it and carries
   it on a half circle around the vertical line through the middle of the hem onto the
   hem corner on its right.

Run with ``run.sh OUTPUT_DIRECTORY [perceive|fold]``. The keypoint model is
``weights/garment_keypoints_2fold`` of the ``robokudo_suturo`` package, or the directory
``KEYPOINT_MODEL`` names; RoboKudo's open-vocabulary detector finds the shirt's box.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
import trimesh
from numpy.typing import NDArray

DEMO_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO_DIRECTORY))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import topdown  # noqa: E402
import topdown22  # noqa: E402
from coraplex.plans.context_extensions import RobotAccess  # noqa: E402
from coraplex.robot_plans.actions.core.navigation import (  # noqa: E402
    LookAtAction,
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.robot_body import (  # noqa: E402
    MoveManipulatorAction,
    MoveTorsoAction,
    ParkArmsAction,
    SetGripperAction,
)
from cramph.composites import Parallel, Sequence  # noqa: E402
from physics_simulators.mujoco_simulator import RGBDFrame  # noqa: E402
from robokudo.utils.file_loader import FileLoader  # noqa: E402
from robokudo.annotators.open_vocabulary_object_detection_annotator import (  # noqa: E402
    OpenVocabularyObjectDetectionAnnotator,
)
from cramph.context import StatechartContext  # noqa: E402
from cramph.statechart import Statechart  # noqa: E402
from cramph.node import StatechartNode  # noqa: E402
from doing_laundry_challenge import (  # noqa: E402
    DoingLaundryChallengeDemonstration,
    PinClothToGripper,
)
from krrood_spatial_math.spatial_types import (  # noqa: E402
    HomogeneousTransformationMatrix,
    Point3,
    Pose,
    Pose2D,
)
from semantic_digital_twin.adapters.multi_sim import MujocoCamera, MujocoSim  # noqa: E402
from semantic_digital_twin.datastructures.definitions import (  # noqa: E402
    GripperState,
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.datastructures.joint_state import JointState  # noqa: E402
from semantic_digital_twin.robots.hsrb import HSRB, HSRBHeadRGBDCamera  # noqa: E402
from semantic_digital_twin.semantic_annotations.semantic_annotations import Desk  # noqa: E402
from semantic_digital_twin.collision_checking.collision_rules import (  # noqa: E402
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    TShirt,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (  # noqa: E402
    BodySpecification,
)
from semantic_digital_twin.world import World  # noqa: E402
from semantic_digital_twin.world_description.cloth import (  # noqa: E402
    ClothSheet,
    Cotton,
    GarmentFile,
)
from semantic_digital_twin.world_description.geometry import Color, Mesh, Scale  # noqa: E402

MODEL = os.environ.get("KEYPOINT_MODEL")
NECK_MIDDLE = topdown22.NAMES.index("neck_middle")
WAIST_LEFT = topdown22.NAMES.index("waist_left")
WAIST_RIGHT = topdown22.NAMES.index("waist_right")


# %% video


@dataclass(kw_only=True)
class SimulationVideo:
    """
    Renders the running simulation from a fixed view every few physics steps and writes
    the frames into a video, the latest head-camera image with its keypoints inset.
    """

    path: Path
    frames_per_second: int = 25
    width: int = 1280
    height: int = 720
    look_at: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    distance: float = 1.15
    azimuth: float = 105.0
    elevation: float = -42.0
    phase: str = ""
    inset: NDArray[np.uint8] | None = None
    _writer: object = None
    _renderer: mujoco.Renderer | None = None
    _model: mujoco.MjModel | None = None
    _camera: mujoco.MjvCamera = field(default_factory=mujoco.MjvCamera)
    frames: int = 0

    def __post_init__(self) -> None:
        self._writer = imageio.get_writer(
            str(self.path),
            fps=self.frames_per_second,
            codec="libx264",
            quality=8,
            macro_block_size=8,
        )
        self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._camera.lookat[:] = self.look_at
        self._camera.distance = self.distance
        self._camera.azimuth = self.azimuth
        self._camera.elevation = self.elevation

    def render(
        self, *, model: mujoco.MjModel, data: mujoco.MjData
    ) -> NDArray[np.uint8]:
        """
        :return: The view of the scene as the physics holds it now.
        """
        if self._model is not model:
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.width)
            model.vis.global_.offheight = max(model.vis.global_.offheight, self.height)
            model.vis.headlight.ambient[:] = 0.45
            model.vis.headlight.diffuse[:] = 0.55
            if self._renderer is not None:
                # freed later, it would take the shapes of the new one with it
                self._renderer.close()
            self._renderer = mujoco.Renderer(model, self.height, self.width)
            self._model = model
        self._renderer.update_scene(data, camera=self._camera)
        return self._renderer.render().copy()

    def capture(self, *, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """
        Append the current view, with the phase and the time written on it.
        """
        frame = self.render(model=model, data=data)
        if self.inset is not None:
            h, w = self.inset.shape[:2]
            frame[10 : 10 + h, self.width - w - 10 : self.width - 10] = self.inset
        cv2.putText(
            frame,
            f"t = {data.time:5.1f} s   {self.phase}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"t = {data.time:5.1f} s   {self.phase}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        self._writer.append_data(frame)
        self.frames += 1

    def hold(self, *, image: NDArray[np.uint8], seconds: float) -> None:
        """
        Show a still image full-frame for a while, such as what the keypoint model found.
        """
        scale = min(self.width / image.shape[1], self.height / image.shape[0])
        still = np.zeros((self.height, self.width, 3), np.uint8)
        resized = cv2.resize(image, None, fx=scale, fy=scale)
        y, x = (
            (self.height - resized.shape[0]) // 2,
            (self.width - resized.shape[1]) // 2,
        )
        still[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        for _ in range(int(seconds * self.frames_per_second)):
            self._writer.append_data(still)
            self.frames += 1

    def close(self) -> None:
        self._writer.close()


# %% keypoints seen by the head camera


@dataclass(kw_only=True)
class SeenKeypoints:
    """
    What the keypoint model found in one head-camera image.
    """

    image: NDArray[np.uint8]
    """The color image, RGB."""
    pixels: NDArray[np.float64]
    """The pixel of every keypoint, one row of u and v each."""
    peaks: NDArray[np.float64]
    """How confident the model is of every keypoint."""
    world_points: NDArray[np.float64]
    """Where every keypoint lies in the world, read off the depth image."""
    box: tuple[float, float, float, float]
    """The garment's box the detector found, x, y, width and height."""
    box_centre_world: NDArray[np.float64]
    """Where the middle of the garment's box lies in the world, read off the depth image."""
    box_points_world: NDArray[np.float64]
    """Where every second pixel inside the garment's box lies in the world, read off the depth image."""
    image_points_world: NDArray[np.float64]
    """Where every pixel lies in the world, as an image of points."""
    depth: NDArray[np.float64]
    """How far from the camera every pixel's point lies, in metres."""


@dataclass(kw_only=True)
class FoldedFootprint:
    """
    Where the folded T-shirt lies on the folding table, in the table's frame: along it in
    x, out towards the robot's side in y.
    """

    along_from: float
    """Where along the table its one end lies, in metres."""
    along_to: float
    """Where along the table its other end lies, in metres."""
    far_edge: float
    """How far out its edge away from the robot lies, in metres."""
    near_edge: float
    """How far out its edge towards the robot lies, in metres."""
    height: float
    """How high above the table top it stands, in metres."""

    @property
    def middle_along(self) -> float:
        """Where along the table its middle lies, in metres."""
        return (self.along_from + self.along_to) / 2


# %% keeping the arm out of the head camera's view


@dataclass(eq=False, repr=False, kw_only=True)
class RaiseArmOutOfView(ParkArmsAction):
    """
    The arm parked upright with its hand pointing up, above what the head camera sees when
    it looks down at the table in front of the robot.
    """

    def park_joint_state(self) -> JointState:
        [arm] = self.arms
        park = arm.get_joint_state_by_type(StaticJointState.PARK)
        targets = {
            connection.name.name: value
            for connection, value in zip(park.connections, park.target_values)
        }
        targets["wrist_flex_joint"] = 0.0
        return JointState(
            connections=list(park.connections),
            target_values=[targets[c.name.name] for c in park.connections],
        )


# %% looking while the base drives


@dataclass(eq=False, repr=False, kw_only=True)
class TurnHeadTowards(LookAtAction):
    """
    Points the head camera at a point in the world with the torso and head alone, leaving
    the base free to drive meanwhile.
    """

    def create_steps(self) -> list[StatechartNode]:
        return [self._point_camera(root=self.robot.get_torso().root)]


# %% carrying cloth slowly


@dataclass(eq=False, repr=False, kw_only=True)
class CarryClothAction(MoveManipulatorAction):
    """
    A move of the hand at most :attr:`carrying_speed` fast, as slowly as a person carries
    the cloth they fold, so the lifted flap lies down rather than bunching up.
    """

    carrying_speed: float = 0.05
    """How fast the hand moves at most, in metres per second."""

    def create_goal(self) -> StatechartNode:
        goal = super().create_goal()
        goal.cruise_linear_velocity = self.carrying_speed
        return goal


# %% the demonstration


@dataclass(kw_only=True)
class KeypointFoldingDemonstration(DoingLaundryChallengeDemonstration):
    """
    Folds the T-shirt on the folding table in half and in half again, grasping where the
    keypoint model finds the neck middle and the hem corners in the head camera's images.
    """

    output: Path = Path(".")
    mode: str = "fold"
    t_shirt_scale: float = 0.45
    t_shirt_mass: float = 0.2 * (0.45 / 0.7) ** 2
    neck_overhang: float = 0.04
    folding_table_pose: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=0.035, y=1.075, yaw=-math.pi / 2
        )
    )
    """Scratch: Marvin's layout, the folding table where his desk stands, against the wall at negative x."""
    folding_table_scale: Scale = field(default_factory=lambda: Scale(1.2, 0.6, 0.766))
    """Scratch: the desk's footprint, a millimetre above its top so the cloth rests on the folding table alone."""
    washing_machine_T_basket: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            y=-0.95, yaw=math.pi
        )
    )
    """Scratch: Marvin's basket placement beside the washing machine."""

    def acquire_world(self) -> World:
        """Scratch: also let the hand and the base touch the desk the folding table stands in."""
        world = super().acquire_world()
        [robot] = world.get_semantic_annotations_by_type(HSRB)
        [arm] = robot.all_arms
        [desk] = world.get_semantic_annotations_by_type(Desk)
        with world.modify_world():
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=[
                        *arm.end_effector.bodies_with_collision,
                        *robot.base_bodies,
                    ],
                    body_group_b=desk.bodies_with_collision,
                )
            )
        return world

    def on_table(self, *, x: float, y: float, z: float) -> NDArray[np.float64]:
        """:return: The point at x, y, z in the folding table's frame, in the world's frame."""
        return (self.folding_table_pose.to_np() @ np.array([x, y, z, 1.0]))[:3]

    def in_table(self, *, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """:return: `point` in the folding table's frame."""
        return (self.folding_table_pose.inverse().to_np() @ np.r_[point[:3], 1.0])[:3]

    @property
    def facing_table_yaw(self) -> float:
        """The yaw of a robot standing at the table's near side, facing it."""
        rotation = self.folding_table_pose.to_np()
        return math.atan2(rotation[1, 0], rotation[0, 0]) - math.pi / 2

    shirt_offset_along_table: float = 0.3
    """How far towards the table's positive x end the T-shirt lies, clear of the wall behind its other end."""
    reaching_distance: float = 0.25
    viewing_distance: float = 0.45
    viewing_shift_left: float = 0.2
    """How far to its left of the T-shirt the robot stands to look at it, the arm on its left out of the way."""
    subdivisions: int = 1
    self_collision: bool = True
    fabric_thickness: float = 6e-4
    """Cotton jersey's thickness, which gives the bending rigidity measured for it (~5e-6 N m)."""
    corner_lift: float = 0.04
    fold_standing_distance: float = 0.28
    """How far out from the near edge the base stands for the first fold, reaching both the neck and the hem."""
    pinch_radius: float = 0.04
    pinch_height: float = 0.015
    hand_position_tolerance: float = 0.015
    half_circle_waypoints: int = 8
    """Into how many straight moves the half circle of a fold is split."""
    carrying_speed: float = 0.12
    """How fast the hand carries the cloth, in metres per second."""
    waypoint_tolerance: float = 0.04
    """How far the hand may pass from a waypoint in the air, where it only has to keep going."""
    record_every_steps: int = 40
    robot_start_pose: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            x=0.785, y=0.575, yaw=math.pi
        )
    )
    """Scratch: the robot starts where it views the T-shirt, so the minute is spent on the shirt."""
    set_aside_along_table: float = -0.15
    """Where along the table, from its middle, the folded T-shirt is put, clear of where the next one is laid out."""
    pressing_pitch: float = math.radians(35)
    """How steeply the pressing hand points down, its underside and its fingertips both on the T-shirt."""
    pressing_standing_distance: float = 0.32
    """How far out from the near edge the base stands to press with the hand nearly level."""
    pressing_height: float = 0.008
    """How high above the table the fingertips press the folded T-shirt's layers together."""
    dragging_speed: float = 0.15
    """How fast the hand drags the folded T-shirt along the table, in metres per second."""
    pressing_gripper_state: GripperState = GripperState.OPEN
    """How the fingers stand while the hand presses: open, they reach down on both sides of the palm that presses."""
    table_top_friction: float = 0.3
    """Assumed sliding friction of cotton on the smooth table top, where MuJoCo's default is 1."""
    next_t_shirt_waiting_place: tuple[float, float] = (3.4, 2.4)
    """Where on the floor, out of the head camera's view, the next T-shirt waits flat until it is laid out."""
    side_step_reach: float = 0.8
    """How far out from the table's near edge the base still steps sideways along it instead of planning a path."""
    side_step_heading_tolerance: float = 0.3
    """How far, in radians, the base may be turned from facing the table to still step sideways along it."""
    base_trace: list = field(default_factory=list)
    """The base's place and heading at each recorded frame, after its simulated time."""
    recorded_states: list = field(default_factory=list)
    """The simulated time and the joint positions at each frame recorded in the mode `set-aside`."""
    estimator: topdown22.Estimator | None = None
    garment_prompts: tuple[str, ...] = (
        "Tshirt",
        "T-shirt",
        "garment",
        "laundry",
        "clothing",
        "cloth",
        "a crumpled garment",
        "a crumpled blue cloth",
        "blue fabric",
    )
    """The texts RoboKudo's open-vocabulary detector looks for the shirt by."""
    garment_detection_threshold: float = 0.1
    garment_detector: OpenVocabularyObjectDetectionAnnotator | None = None
    head_camera_mount: MujocoCamera | None = None
    video: SimulationVideo | None = None
    log: dict = field(default_factory=dict)

    # %% scene

    @property
    def flat_t_shirt_pose(self) -> HomogeneousTransformationMatrix:
        """
        The T-shirt in the middle of the folding table's length, its hem towards the far
        side and its neck hanging :attr:`neck_overhang` over the near long side, at
        positive y.
        """
        (neck_x, _, _), _ = self.t_shirt_bounds
        return self.folding_table_pose @ HomogeneousTransformationMatrix.from_xyz_rpy(
            x=self.shirt_offset_along_table,
            y=self.folding_table_scale.y / 2 + self.neck_overhang + neck_x,
            z=self.folding_table_scale.z + self.t_shirt_lift_above_table,
            yaw=-math.pi / 2,
        )

    def populate_scene(self, world: World) -> None:
        super().populate_scene(world)
        cloth = self.flat_t_shirt(world=world).get_simulator_property_of_type(
            ClothSheet
        )
        cloth.collides_with_itself = self.self_collision
        cloth.color = Color(hue=0.61, saturation=0.72, value=0.62)
        cloth.fabric = Cotton(thickness=self.fabric_thickness)
        if self.subdivisions:
            cloth.surface = Mesh(
                filename=str(self.subdivided_t_shirt_file()),
                origin=self.flat_t_shirt_pose,
                scale=Scale(self.t_shirt_scale, self.t_shirt_scale, self.t_shirt_scale),
            )
        self.add_next_t_shirt(world=world, cloth=cloth)

    @property
    def next_t_shirt_offset(self) -> NDArray[np.float64]:
        """:return: How far the next T-shirt's waiting place lies from where the first lies flat."""
        flat = self.flat_t_shirt_pose.to_np()[:3, 3]
        x, y = self.next_t_shirt_waiting_place
        return np.array([x, y, 0.003]) - flat

    def add_next_t_shirt(self, *, world: World, cloth: ClothSheet) -> None:
        """
        Add the next T-shirt, the first one moved flat onto the floor at
        :attr:`next_t_shirt_waiting_place`, since a simulation cannot add a cloth while it runs.
        """
        offset = self.next_t_shirt_offset
        waiting_pose = (
            HomogeneousTransformationMatrix.from_xyz_rpy(
                x=float(offset[0]), y=float(offset[1]), z=float(offset[2])
            )
            @ self.flat_t_shirt_pose
        )
        t_shirt = TShirt(
            root=BodySpecification(name="next_t_shirt").spawn(
                world, parent_T_self=waiting_pose
            )
        )
        with world.modify_world():
            world.add_semantic_annotation(t_shirt)
            t_shirt.add_simulator_property(
                ClothSheet(
                    name="next_t_shirt",
                    surface=Mesh(
                        filename=cloth.surface.filename,
                        origin=waiting_pose,
                        scale=cloth.surface.scale,
                    ),
                    mass=cloth.mass,
                    fabric=cloth.fabric,
                    color=cloth.color,
                    collides_with_itself=cloth.collides_with_itself,
                )
            )

    def lay_out_next_t_shirt(self) -> None:
        """Lay the next T-shirt out where the first lay flat, at rest."""
        self.place_cloth(flex_name="next_t_shirt", positions=None)

    def place_cloth(
        self, *, flex_name: str, positions: NDArray[np.float64] | None
    ) -> None:
        """
        Put every vertex of a cloth at rest at `positions`, one row each, or, given None,
        where the first T-shirt lay flat, moved by :attr:`next_t_shirt_offset`.
        """
        simulator = self.simulation.simulator
        model, data = simulator._mj_model, simulator._mj_data
        flex = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, flex_name)
        first = model.flex_vertadr[flex]
        vertex_bodies = model.flex_vertbodyid[first : first + model.flex_vertnum[flex]]
        displacements = (
            np.tile(-self.next_t_shirt_offset, (len(vertex_bodies), 1))
            if positions is None
            else positions - model.body_pos[vertex_bodies]
        )
        for vertex_body, displacement in zip(vertex_bodies, displacements):
            joint = model.body_jntadr[vertex_body]
            for axis in range(3):
                data.qpos[model.jnt_qposadr[joint + axis]] = displacement[axis]
                data.qvel[model.jnt_dofadr[joint + axis]] = 0.0
        mujoco.mj_forward(model, data)

    def subdivided_t_shirt_file(self) -> Path:
        """
        :return: The T-shirt's file with every triangle split into four
            :attr:`subdivisions` times, its seams still shared.
        """
        path = self.output / f"t_shirt_subdivided_{self.subdivisions}.obj"
        surface = Mesh(filename=str(GarmentFile.T_SHIRT.path)).mesh.copy()
        surface.merge_vertices(merge_tex=True, merge_norm=True)
        vertices, faces = surface.vertices, surface.faces
        for _ in range(self.subdivisions):
            vertices, faces = trimesh.remesh.subdivide(vertices, faces)
        trimesh.Trimesh(vertices, faces, process=False).export(path)
        return path

    def build_simulation(self, world: World) -> MujocoSim:
        [camera] = world.get_semantic_annotations_by_type(HSRBHeadRGBDCamera)
        self.head_camera_mount = MujocoCamera.mount(camera=camera)
        simulation = super().build_simulation(world)
        camera.root.simulator_additional_properties.remove(self.head_camera_mount)
        return simulation

    # %% recording

    def start_recording(self) -> None:
        simulator = self.simulation.simulator
        self.video = SimulationVideo(
            path=self.output / "keypoint_fold.mp4",
            look_at=self.on_table(x=self.shirt_offset_along_table, y=0.12, z=0.8),
            azimuth=105.0 + math.degrees(self.facing_table_yaw + math.pi / 2),
        )
        step = simulator.step
        model = simulator._mj_model
        base_footprint = next(
            name
            for body in range(model.nbody)
            if (
                name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
            ).endswith("base_footprint")
        )

        slippery_model = None

        def step_and_record() -> None:
            """Step the simulation, keep the table top smooth and record every so many steps."""
            nonlocal slippery_model
            if simulator._mj_model is not slippery_model:
                slippery_model = simulator._mj_model
                self.make_table_top_smooth(model=slippery_model)
            step()
            if simulator.current_number_of_steps % self.record_every_steps == 0:
                # the simulator replaces its model and data whenever it welds the cloth on
                model, data = simulator._mj_model, simulator._mj_data
                base_body = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, base_footprint
                )
                self.video.capture(model=model, data=data)
                if self.mode == "set-aside":
                    self.recorded_states.append((float(data.time), data.qpos.copy()))
                    if len(self.recorded_states) == 1:
                        mujoco.mj_saveModel(model, str(self.output / "model.mjb"), None)
                rotation = data.xmat[base_body].reshape(3, 3)
                self.base_trace.append(
                    (
                        round(float(data.time), 3),
                        self.video.phase,
                        round(float(data.xpos[base_body][0]), 4),
                        round(float(data.xpos[base_body][1]), 4),
                        round(math.atan2(rotation[1, 0], rotation[0, 0]), 4),
                    )
                )

        simulator.step = step_and_record

    def make_table_top_smooth(self, *, model: mujoco.MjModel) -> None:
        """Let :attr:`table_top_friction` decide every contact with the tables the cloth lies on."""
        for name in ("folding_table", "desk"):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            geoms = np.flatnonzero(model.geom_bodyid == body)
            model.geom_friction[geoms, 0] = self.table_top_friction
            model.geom_priority[geoms] = 1

    # %% perception

    def see_keypoints(self, *, name: str) -> SeenKeypoints:
        """
        Capture the head camera's color and depth images, find the keypoints in the color
        image and read where they lie in the world off the depth image.
        """
        simulator = self.simulation.simulator
        camera = self.head_camera_mount
        width, height = (int(v) for v in camera.resolution)
        frame = simulator.capture_rgbd(
            camera_name=camera.name, height=height, width=width
        ).result
        color = np.ascontiguousarray(frame.color)
        path = self.output / f"{name}_head_camera.png"
        cv2.imwrite(str(path), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
        box = self.garment_box(image=color, name=name)
        if box is None:
            box = self.projected_cloth_box(frame=frame, width=width, height=height)
            self.log[f"{name}_box_from"] = "cloth vertices (the detector found nothing)"
        else:
            self.log[f"{name}_box_from"] = "open-vocabulary detector"
        pixels, peaks = self.estimator.estimate(image=color, box=box)
        world_points = self.back_project(
            frame=frame, pixels=pixels, width=width, height=height
        )
        x, y, w, h = box
        [box_centre_world] = self.back_project(
            frame=frame, pixels=[(x + w / 2, y + h / 2)], width=width, height=height
        )
        image_points = self.image_points(frame=frame)
        return SeenKeypoints(
            image=color,
            pixels=pixels,
            peaks=peaks,
            world_points=world_points,
            box=tuple(float(v) for v in box),
            box_centre_world=box_centre_world,
            box_points_world=image_points[
                max(0, int(y)) : int(y + h) : 2, max(0, int(x)) : int(x + w) : 2
            ].reshape(-1, 3),
            image_points_world=image_points,
            depth=np.asarray(frame.depth),
        )

    def garment_box(self, *, image: NDArray[np.uint8], name: str):
        """
        :return: The box, x, y, width and height, of the best-scoring detection of RoboKudo's
            open-vocabulary detector over :attr:`garment_prompts`; None if it found nothing.
        """
        if self.garment_detector is None:
            descriptor = OpenVocabularyObjectDetectionAnnotator.Descriptor()
            descriptor.parameters = descriptor.Parameters()
            descriptor.parameters.classes = list(self.garment_prompts)
            descriptor.parameters.detection_threshold = self.garment_detection_threshold
            self.garment_detector = OpenVocabularyObjectDetectionAnnotator(
                descriptor=descriptor
            )
        hypotheses = self.garment_detector.detect_objects(
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        )
        self.log[f"{name}_detections"] = [
            {
                "prompt": h.annotations[0].classname,
                "confidence": h.annotations[0].confidence,
                "box": [
                    h.roi.roi.pos.x,
                    h.roi.roi.pos.y,
                    h.roi.roi.width,
                    h.roi.roi.height,
                ],
            }
            for h in hypotheses
        ]
        if not hypotheses:
            return None
        best = max(hypotheses, key=lambda h: h.annotations[0].confidence)
        roi = best.roi.roi
        return (float(roi.pos.x), float(roi.pos.y), float(roi.width), float(roi.height))

    def camera_rotation(self, *, frame) -> NDArray[np.float64]:
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(frame.camera_quaternion, float))
        return rotation.reshape(3, 3)

    def back_project(self, *, frame, pixels, width, height) -> NDArray[np.float64]:
        fx, fy = self.head_camera_mount.focal_pixel
        depth = frame.depth
        points = []
        for u, v in pixels:
            iu, iv = (
                int(np.clip(round(u), 0, width - 1)),
                int(np.clip(round(v), 0, height - 1)),
            )
            window = depth[max(0, iv - 2) : iv + 3, max(0, iu - 2) : iu + 3]
            d = float(np.median(window))
            optical = np.array([(u - width / 2) / fx * d, (v - height / 2) / fy * d, d])
            points.append(
                np.asarray(frame.camera_position)
                + self.camera_rotation(frame=frame) @ optical
            )
        return np.array(points)

    def image_points(self, *, frame: RGBDFrame) -> NDArray[np.float64]:
        """:return: Where every pixel of the image lies in the world, as an image of points."""
        fx, fy = self.head_camera_mount.focal_pixel
        depth = np.asarray(frame.depth)
        height, width = depth.shape
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        optical = np.stack(
            [(u - width / 2) / fx * depth, (v - height / 2) / fy * depth, depth],
            axis=-1,
        )
        return (
            np.asarray(frame.camera_position)
            + optical @ self.camera_rotation(frame=frame).T
        )

    def project(self, *, frame, points, width, height) -> NDArray[np.float64]:
        fx, fy = self.head_camera_mount.focal_pixel
        optical = (points - np.asarray(frame.camera_position)) @ self.camera_rotation(
            frame=frame
        )
        return np.c_[
            optical[:, 0] / optical[:, 2] * fx + width / 2,
            optical[:, 1] / optical[:, 2] * fy + height / 2,
        ]

    def projected_cloth_box(self, *, frame, width, height):
        vertices = self.cloth_vertices()
        uv = self.project(frame=frame, points=vertices, width=width, height=height)
        (x0, y0), (x1, y1) = uv.min(0), uv.max(0)
        return (x0, y0, x1 - x0, y1 - y0)

    def cloth_vertices(self) -> NDArray[np.float64]:
        t_shirt = self.flat_t_shirt(world=self.simulation.world)
        return self.simulation.cloth_vertex_positions(
            cloth=t_shirt.get_simulator_property_of_type(ClothSheet)
        )

    def drawn_keypoints(self, *, seen: SeenKeypoints, title: str) -> NDArray[np.uint8]:
        image = cv2.cvtColor(seen.image, cv2.COLOR_RGB2BGR)
        image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        x, y, w, h = seen.box
        cv2.rectangle(
            image,
            (int(2 * x), int(2 * y)),
            (int(2 * (x + w)), int(2 * (y + h))),
            (200, 200, 200),
            1,
        )
        for k in range(len(topdown22.NAMES)):
            if seen.peaks[k] < 0.1:
                continue
            u, v = (int(2 * c) for c in seen.pixels[k])
            colour = {
                NECK_MIDDLE: (0, 255, 0),
                WAIST_LEFT: (0, 0, 255),
                WAIST_RIGHT: (0, 0, 255),
            }.get(k, (255, 0, 255) if "left" in topdown22.NAMES[k] else (0, 200, 255))
            radius = 9 if k in (NECK_MIDDLE, WAIST_LEFT, WAIST_RIGHT) else 5
            cv2.circle(image, (u, v), radius, colour, -1)
            cv2.circle(image, (u, v), radius, (0, 0, 0), 1)
        cv2.putText(
            image,
            title,
            (12, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            title,
            (12, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def report(self, *, name: str, seen: SeenKeypoints) -> None:
        entry = {
            topdown22.NAMES[k]: {
                "world": np.round(seen.world_points[k], 3).tolist(),
                "peak": round(float(seen.peaks[k]), 3),
            }
            for k in (NECK_MIDDLE, WAIST_LEFT, WAIST_RIGHT)
        }
        entry.update(self.ground_truth_errors(seen=seen))
        self.log[name] = entry
        print(name, json.dumps(entry), flush=True)
        (self.output / "log.json").write_text(json.dumps(self.log, indent=1))

    def ground_truth_errors(self, *, seen: SeenKeypoints) -> dict:
        """
        How far the found neck middle and hem corners lie from the cloth's own vertices
        there: the neck middle from the nearer of the front and back middle of the neckline.
        """
        vertices = self.cloth_vertices()
        hem = [
            vertices[self.landmark_vertices[landmark]]
            for landmark in self.hem_landmarks
        ]
        neck = vertices[self.neck_middle_vertices]
        found_corners = seen.world_points[[WAIST_LEFT, WAIST_RIGHT]]
        corner_error = (
            min(
                np.linalg.norm(found_corners[0] - hem[0])
                + np.linalg.norm(found_corners[1] - hem[1]),
                np.linalg.norm(found_corners[0] - hem[1])
                + np.linalg.norm(found_corners[1] - hem[0]),
            )
            / 2
        )
        return {
            "neck_middle_error_m": round(
                float(
                    np.linalg.norm(neck - seen.world_points[NECK_MIDDLE], axis=1).min()
                ),
                3,
            ),
            "hem_corner_error_m": round(float(corner_error), 3),
        }

    @property
    def hem_landmarks(self):
        return [
            landmark
            for landmark in self.landmark_vertices
            if landmark.value.endswith("hem")
        ]

    def find_landmark_vertices(self) -> None:
        t_shirt = self.flat_t_shirt(world=self.simulation.world)
        world_P_vertices = np.asarray(
            t_shirt.get_simulator_property_of_type(ClothSheet).starting_surface.vertices
        )
        garment_P_vertices = (
            np.c_[world_P_vertices, np.ones(len(world_P_vertices))]
            @ self.flat_t_shirt_pose.inverse().to_np().T
        )[:, :3]
        self.landmark_vertices = self.t_shirt_landmark_layout.landmark_vertices(
            garment_P_vertices=garment_P_vertices, scale=self.t_shirt_scale
        )
        centre_line = (
            np.abs(garment_P_vertices[:, 1]) < 0.012 * self.t_shirt_scale / 0.45
        )
        collar = centre_line & (garment_P_vertices[:, 0] < 0.2 * self.t_shirt_scale)
        self.neck_middle_vertices = np.nonzero(collar)[0]

    # %% plan

    def load_keypoint_model(self) -> None:
        """Load the keypoint model ``KEYPOINT_MODEL`` names, or the one of the installed robokudo_suturo."""
        self.estimator = topdown22.Estimator(
            MODEL
            or FileLoader.get_path_to_file_in_ros_package(
                ros_pkg_name="robokudo_suturo",
                relative_path="weights/garment_keypoints_2fold",
            )
        )

    def perform_plan(self, world: World) -> None:
        self.find_landmark_vertices()
        self.load_keypoint_model()
        self.start_recording()
        wall = time.time()
        t_shirt = self.flat_t_shirt(world=world)
        if self.mode == "set-aside":
            self.place_cloth(
                flex_name=t_shirt.get_simulator_property_of_type(ClothSheet).name,
                positions=np.load(os.environ["FOLDED_STATE"]),
            )
            self.set_aside_and_lay_out_next(world=world, t_shirt=t_shirt, wall=wall)
            return
        self.mark_phase(phase="1. look at the T-shirt")
        self.execute_statechart(world, self.build_look)
        seen = self.see_keypoints(name="spread")
        self.report(name="spread", seen=seen)
        drawn = self.drawn_keypoints(
            seen=seen, title="keypoints on the spread T-shirt (round-6 model)"
        )
        cv2.imwrite(
            str(self.output / "spread_keypoints.png"),
            cv2.cvtColor(drawn, cv2.COLOR_RGB2BGR),
        )
        self.video.inset = cv2.resize(drawn, (320, 240))
        self.video.hold(image=drawn, seconds=3)
        if self.mode == "perceive":
            self.finish(wall=wall)
            return
        neck = self.onto_table(point=seen.world_points[NECK_MIDDLE])
        hem_middle = self.onto_table(
            point=seen.world_points[[WAIST_LEFT, WAIST_RIGHT]].mean(0)
        )
        self.log["fold_1"] = {
            "grasped": neck.to_np()[:3].round(3).tolist(),
            "target": hem_middle.to_np()[:3].round(3).tolist(),
        }
        self.mark_phase(phase="2. neck middle onto hem middle")
        neck_point, hem_point = neck.to_np()[:3], hem_middle.to_np()[:3]
        standing = self.standing_across(
            point=(neck_point + hem_point) / 2,
            distance=self.fold_standing_distance,
            world=world,
        )
        self.execute_statechart(
            world,
            lambda context: self.build_half_circle_fold(
                context=context,
                t_shirt=t_shirt,
                grasped=neck_point,
                target=hem_point,
                standing=standing,
                name="fold_1",
            ),
        )
        self.mark_phase(phase="3. look again")
        self.execute_statechart(world, self.build_look)
        seen = self.see_keypoints(name="folded_once")
        self.report(name="folded_once", seen=seen)
        drawn = self.drawn_keypoints(seen=seen, title="keypoints after the first fold")
        cv2.imwrite(
            str(self.output / "folded_once_keypoints.png"),
            cv2.cvtColor(drawn, cv2.COLOR_RGB2BGR),
        )
        self.video.inset = cv2.resize(drawn, (320, 240))
        self.video.hold(image=drawn, seconds=3)
        left, right = self.corners_left_and_right(seen=seen)
        self.log["fold_2"] = {
            "grasped": left.round(3).tolist(),
            "target": right.round(3).tolist(),
        }
        self.mark_phase(phase="4. left hem corner over a half circle onto the right")
        standing = self.standing_across(
            point=(left + right) / 2, distance=self.reaching_distance, world=world
        )
        self.execute_statechart(
            world,
            lambda context: self.build_half_circle_fold(
                context=context,
                t_shirt=t_shirt,
                grasped=left,
                target=right,
                standing=standing,
                name="fold_2",
            ),
        )
        self.set_aside_and_lay_out_next(world=world, t_shirt=t_shirt, wall=wall)

    def set_aside_and_lay_out_next(
        self, *, world: World, t_shirt: TShirt, wall: float
    ) -> None:
        """Look at the folded T-shirt, set it aside and lay the next one out."""
        self.mark_phase(phase="5. look at the folded T-shirt")
        self.execute_statechart(world, self.build_look)
        seen = self.see_keypoints(name="folded_twice")
        np.save(self.output / "folded_twice.npy", self.cloth_vertices())
        drawn = self.drawn_keypoints(seen=seen, title="after the second fold")
        cv2.imwrite(
            str(self.output / "folded_twice_keypoints.png"),
            cv2.cvtColor(drawn, cv2.COLOR_RGB2BGR),
        )
        footprint = self.folded_footprint(seen=seen)
        self.log["set_aside"] = {"footprint_in_table": asdict(footprint)}
        self.mark_phase(phase="6. set the folded T-shirt aside")
        self.execute_statechart(
            world,
            lambda context: self.build_set_aside(context=context, footprint=footprint),
        )
        np.save(self.output / "folded_after_set_aside.npy", self.cloth_vertices())
        self.mark_phase(phase="7. the next T-shirt is laid out")
        self.lay_out_next_t_shirt()
        self.log["cycle_seconds"] = round(
            self.simulation.simulator.current_simulation_time
            - min(self.log["phase_start_seconds"].values()),
            2,
        )
        self.execute_statechart(world, self.build_look)
        seen = self.see_keypoints(name="next")
        cv2.imwrite(
            str(self.output / "next_keypoints.png"),
            cv2.cvtColor(
                self.drawn_keypoints(seen=seen, title="the next T-shirt"),
                cv2.COLOR_RGB2BGR,
            ),
        )
        np.save(self.output / "folded_set_aside.npy", self.cloth_vertices())
        self.finish(wall=wall)

    def finish(self, *, wall: float) -> None:
        np.save(self.output / "cloth_end.npy", self.cloth_vertices())
        self.log["simulated_seconds"] = round(
            self.simulation.simulator.current_simulation_time, 1
        )
        self.log["wall_seconds"] = round(time.time() - wall, 1)
        self.log["video_frames"] = self.video.frames
        (self.output / "log.json").write_text(json.dumps(self.log, indent=1))
        (self.output / "base_trace.json").write_text(json.dumps(self.base_trace))
        if self.recorded_states:
            np.savez(
                self.output / "states.npz",
                time=[state[0] for state in self.recorded_states],
                qpos=np.array([state[1] for state in self.recorded_states]),
            )
        self.video.close()

    def folded_footprint(self, *, seen: SeenKeypoints) -> FoldedFootprint:
        """
        :return: Where the folded T-shirt lies on the table, from the depth image's points
            inside its box that stand above the table top.
        """
        table_T_world = self.folding_table_pose.inverse().to_np()
        points = seen.box_points_world @ table_T_world[:3, :3].T + table_T_world[:3, 3]
        top = self.folding_table_scale.z
        on_cloth = (
            (points[:, 2] > top + 0.003)
            & (np.abs(points[:, 0]) < self.folding_table_scale.x / 2)
            & (np.abs(points[:, 1]) < self.folding_table_scale.y / 2)
        )
        cloth = points[on_cloth]
        (along_from, far_edge, _), (along_to, near_edge, highest) = np.percentile(
            cloth, [2, 98], axis=0
        )
        return FoldedFootprint(
            along_from=float(along_from),
            along_to=float(along_to),
            far_edge=float(far_edge),
            near_edge=float(near_edge),
            height=float(highest - top),
        )

    def onto_table(self, *, point: NDArray[np.float64]) -> Point3:
        """
        :return: The point moved onto the folding table's top, 1 cm in from its edges, if
            it lies past them, such as on the neck hanging over the edge.
        """
        table_T_world = self.folding_table_pose.inverse().to_np()
        table_P = (table_T_world @ np.r_[point, 1])[:3]
        half = np.array(
            [
                self.folding_table_scale.x / 2 - 0.01,
                self.folding_table_scale.y / 2 - 0.01,
            ]
        )
        table_P[:2] = np.clip(table_P[:2], -half, half)
        table_P[2] = max(table_P[2], self.folding_table_scale.z)
        world_P = self.folding_table_pose.to_np() @ np.r_[table_P, 1]
        return Point3(*world_P[:3], reference_frame=self.simulation.world.root)

    def corners_left_and_right(self, *, seen: SeenKeypoints):
        """
        :return: The hem corner on the robot's left as it faces the table from the near
            side, and the one on its right.
        """
        corners = [
            self.onto_table(point=seen.world_points[k]).to_np()[:3]
            for k in (WAIST_LEFT, WAIST_RIGHT)
        ]
        # facing the table, the robot's left is the table's positive x
        return tuple(sorted(corners, key=lambda c: -self.in_table(point=c)[0]))

    def viewing_pose(self, *, world: World) -> Pose2D:
        viewing = self.on_table(
            x=self.shirt_offset_along_table + self.viewing_shift_left,
            y=self.folding_table_scale.y / 2 + self.viewing_distance,
            z=0.0,
        )
        return Pose2D.from_xy_yaw(
            x=float(viewing[0]),
            y=float(viewing[1]),
            yaw=self.facing_table_yaw,
            reference_frame=world.root,
        )

    def build_look(self, context: StatechartContext) -> Statechart:
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms
        world = context.world
        look_target = self.on_table(
            x=self.shirt_offset_along_table, y=0.2, z=self.folding_table_scale.z
        )
        look_pose = Pose.from_xyz_rpy(
            x=float(look_target[0]),
            y=float(look_target[1]),
            z=float(look_target[2]),
            reference_frame=world.root,
        )
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    # the torso, arm and head reach the perceiving pose as the base drives,
                    # done once all four are there together
                    Parallel(
                        nodes=[
                            self.base_move(
                                goal=self.viewing_pose(world=world), world=world
                            ),
                            # in this order, or the hand and the tilting head hold each
                            # other off
                            Sequence(
                                nodes=[
                                    MoveTorsoAction(torso_state=TorsoState.HIGH),
                                    RaiseArmOutOfView(arms=[arm]),
                                    TurnHeadTowards(look_target=look_pose),
                                ]
                            ),
                        ]
                    ),
                    LookAtAction(look_target=look_pose),
                ]
            )
        )
        return statechart

    def base_move(self, *, goal: Pose2D, world: World) -> StatechartNode:
        """
        :return: A drive straight to `goal`, sideways on the omnidirectional base without
            turning, when the base already faces the table from its near side and `goal`
            does too; otherwise a drive around the furniture.
        """
        robot = world.get_semantic_annotations_by_type(HSRB)[0]
        world_T_base = world.compute_forward_kinematics_np(world.root, robot.root)
        base_yaw = math.atan2(world_T_base[1, 0], world_T_base[0, 0])
        goal_point = np.array([float(goal.x), float(goal.y), 0.0])
        if self.in_front_of_table(
            point=world_T_base[:3, 3], yaw=base_yaw
        ) and self.in_front_of_table(point=goal_point, yaw=float(goal.yaw)):
            return NavigateAction(
                planar_goal_pose=goal, threshold=self.table_arrival_threshold
            )
        return PathPlanningNavigateAction(
            planar_goal_pose=goal, threshold=self.table_arrival_threshold
        )

    def in_front_of_table(self, *, point: NDArray[np.float64], yaw: float) -> bool:
        """
        :return: Whether a base at `point` with heading `yaw` stands in the strip along
            the table's near side, out to :attr:`side_step_reach`, facing the table.
        """
        table_P = self.in_table(point=point)
        heading_error = math.remainder(yaw - self.facing_table_yaw, math.tau)
        out_from_edge = float(table_P[1]) - self.folding_table_scale.y / 2
        return (
            abs(heading_error) < self.side_step_heading_tolerance
            and 0.0 < out_from_edge < self.side_step_reach
            and abs(float(table_P[0])) < self.folding_table_scale.x / 2
        )

    def standing_across(
        self, *, point: NDArray[np.float64], distance: float, world: World
    ) -> Pose2D:
        """
        :return: Where the robot stands behind the table's near edge, `distance` out from
            it and level with `point` along it, facing the table.
        """
        standing = self.on_table(
            x=float(self.in_table(point=point)[0]),
            y=self.folding_table_scale.y / 2 + distance,
            z=0.0,
        )
        return Pose2D.from_xy_yaw(
            x=float(standing[0]),
            y=float(standing[1]),
            yaw=self.facing_table_yaw,
            reference_frame=world.root,
        )

    def pitch_reaching(self, *, point: NDArray[np.float64], standing: Pose2D) -> float:
        """
        :return: How steeply the hand points down to pinch `point`: nearly straight down
            close to the base, where the wrist cannot bend back far enough for
            :attr:`pinch_pitch`, and :attr:`pinch_pitch` from :attr:`pinching_distance` on.
        """
        reach = math.hypot(
            float(point[0]) - float(standing.x), float(point[1]) - float(standing.y)
        )
        near, far = 0.3, self.pinching_distance
        share = float(np.clip((reach - near) / (far - near), 0.0, 1.0))
        return math.radians(85) + share * (self.pinch_pitch - math.radians(85))

    def build_half_circle_fold(
        self,
        *,
        context: StatechartContext,
        t_shirt: TShirt,
        grasped: NDArray[np.float64],
        target: NDArray[np.float64],
        standing: Pose2D,
        name: str,
    ) -> Statechart:
        """
        :return: A statechart pinching the cloth at `grasped`, lifting it by
            :attr:`corner_lift` and carrying it on a half circle in the vertical plane
            through `grasped` and `target`, around the vertical line through the middle
            between them, down onto `target`.
        """
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms
        world = context.world
        middle = (grasped + target) / 2
        radial = grasped - middle
        radius = float(np.linalg.norm(radial[:2]))
        radial = np.r_[radial[:2] / radius, 0.0]
        table_top = max(float(grasped[2]), float(target[2]))

        def hand(
            p: NDArray[np.float64],
            height: float,
            carrying: bool = False,
            in_the_air: bool = False,
        ) -> MoveManipulatorAction:
            """:return: A move of the hand to `height` above a point, slowly if it carries cloth."""
            node = self.hand_above(
                arm=arm,
                pitch=self.pitch_reaching(point=p, standing=standing),
                point=Point3(*p, reference_frame=world.root),
                height=height,
                standing_pose=standing,
            )
            if not carrying:
                return node
            return CarryClothAction(
                arm=node.arm,
                position_threshold=(
                    self.waypoint_tolerance if in_the_air else node.position_threshold
                ),
                orientation_threshold=node.orientation_threshold,
                goal_pose=node.goal_pose,
                carrying_speed=self.carrying_speed,
            )

        circle = []
        for angle in np.linspace(0, math.pi, self.half_circle_waypoints + 1)[1:]:
            along = middle + radius * math.cos(angle) * radial
            along[2] = table_top
            circle.append(
                hand(
                    along,
                    self.pinch_height + self.corner_lift + radius * math.sin(angle),
                    carrying=True,
                    in_the_air=True,
                )
            )
        landing = middle - radius * radial
        landing[2] = table_top
        self.log[f"{name}_half_circle"] = {
            "centre": middle.round(3).tolist(),
            "radius": round(radius, 3),
            "standing": [round(float(standing.x), 3), round(float(standing.y), 3)],
        }
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    # the hand opens as the base steps to where it reaches the cloth
                    Parallel(
                        nodes=[
                            self.base_move(goal=standing, world=world),
                            # the hand leaves the head before its fingers open
                            Sequence(
                                nodes=[
                                    ParkArmsAction(arms=[arm]),
                                    SetGripperAction(
                                        gripper_configuration=arm.end_effector.default_configuration(
                                            GripperState.OPEN
                                        )
                                    ),
                                ]
                            ),
                        ]
                    ),
                    hand(grasped, self.approach_height),
                    hand(grasped, self.pinch_height),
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
                    hand(grasped, self.pinch_height + self.corner_lift, carrying=True),
                    *circle,
                    hand(landing, self.pinch_height, carrying=True),
                    SetGripperAction(
                        gripper_configuration=arm.end_effector.default_configuration(
                            GripperState.OPEN
                        )
                    ),
                    hand(landing, self.approach_height),
                ]
            )
        )
        return statechart

    def build_set_aside(
        self,
        *,
        context: StatechartContext,
        footprint: FoldedFootprint,
    ) -> Statechart:
        """
        :return: A statechart pressing the hand onto the folded T-shirt and dragging it flat
            along the table, its middle to :attr:`set_aside_along_table`.
        """
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms
        world = context.world
        top = self.folding_table_scale.z
        out = footprint.far_edge
        drag_from, drag_to = footprint.middle_along, self.set_aside_along_table
        standing = self.standing_across(
            point=self.on_table(x=(drag_from + drag_to) / 2, y=0.0, z=top),
            distance=self.pressing_standing_distance,
            world=world,
        )

        def hand_across(
            along: float, height: float, speed: float | None = None
        ) -> MoveManipulatorAction:
            """:return: A move of the hand, laid across the T-shirt, to `height` above the table."""
            p = self.on_table(x=along, y=out, z=top + height)
            goal_pose = arm.end_effector.tool_frame_goal_for_grasp(
                Pose.from_xyz_rpy(
                    x=float(p[0]),
                    y=float(p[1]),
                    z=float(p[2]),
                    pitch=self.pressing_pitch,
                    yaw=self.facing_table_yaw,
                    reference_frame=world.root,
                )
            )
            if speed is None:
                return MoveManipulatorAction(
                    arm=arm,
                    position_threshold=self.hand_position_tolerance,
                    orientation_threshold=self.hand_orientation_tolerance,
                    goal_pose=goal_pose,
                )
            return CarryClothAction(
                arm=arm,
                position_threshold=self.hand_position_tolerance,
                orientation_threshold=self.hand_orientation_tolerance,
                goal_pose=goal_pose,
                carrying_speed=speed,
            )

        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    Parallel(
                        nodes=[
                            self.base_move(goal=standing, world=world),
                            Sequence(
                                nodes=[
                                    ParkArmsAction(arms=[arm]),
                                    SetGripperAction(
                                        gripper_configuration=arm.end_effector.default_configuration(
                                            self.pressing_gripper_state
                                        ),
                                        tolerate_finger_stall=True,
                                    ),
                                ]
                            ),
                        ]
                    ),
                    hand_across(drag_from, self.approach_height),
                    hand_across(drag_from, self.pressing_height),
                    hand_across(
                        drag_to, self.pressing_height, speed=self.dragging_speed
                    ),
                    hand_across(drag_to, self.approach_height),
                ]
            )
        )
        return statechart

    def mark_phase(self, *, phase: str) -> None:
        """Write `phase` on the video and note when, in simulated seconds, it began."""
        self.video.phase = phase
        self.log.setdefault("phase_start_seconds", {})[phase] = round(
            self.simulation.simulator.current_simulation_time, 2
        )


# %% running it


def main() -> None:
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    topdown.configure(576, 432)
    topdown.decode = topdown22.decode_dark
    demonstration = KeypointFoldingDemonstration(
        headless=True,
        output=output,
        mode=sys.argv[2] if len(sys.argv) > 2 else "fold",
        subdivisions=int(os.environ.get("SUBDIVISIONS", "0")),
        self_collision=os.environ.get("SELF_COLLISION", "1") == "1",
    )
    demonstration.run()
    print("LOG", json.dumps(demonstration.log), flush=True)


if __name__ == "__main__":
    main()
