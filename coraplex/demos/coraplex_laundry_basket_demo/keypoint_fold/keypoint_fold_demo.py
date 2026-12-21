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
from dataclasses import dataclass, field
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
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.robot_body import (  # noqa: E402
    MoveManipulatorAction,
    MoveTorsoAction,
    ParkArmsAction,
    SetGripperAction,
)
from cramph.composites import Sequence  # noqa: E402
from robokudo.utils.file_loader import FileLoader  # noqa: E402
from robokudo.annotators.open_vocabulary_object_detection_annotator import (  # noqa: E402
    OpenVocabularyObjectDetectionAnnotator,
)
from cramph.context import StatechartContext  # noqa: E402
from cramph.statechart import Statechart  # noqa: E402
from cramph.node import StatechartNode  # noqa: E402
from doing_laundry_challenge import (  # noqa: E402
    DoingLaundryChallengeDemonstration,
    FoldingTableEdge,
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
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    TShirt,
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
    half_circle_waypoints: int = 12
    carrying_speed: float = 0.05
    record_every_steps: int = 40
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
        table = self.folding_table_pose.to_np()[:3, 3]
        self.video = SimulationVideo(
            path=self.output / "keypoint_fold.mp4",
            look_at=table + np.array([self.shirt_offset_along_table, 0.12, 0.8]),
        )
        step = simulator.step

        def step_and_record() -> None:
            step()
            if simulator.current_number_of_steps % self.record_every_steps == 0:
                self.video.capture(model=simulator._mj_model, data=simulator._mj_data)

        simulator.step = step_and_record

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
        pixels, peaks = self.estimator.estimate(color, box)
        world_points = self.back_project(
            frame=frame, pixels=pixels, width=width, height=height
        )
        return SeenKeypoints(
            image=color,
            pixels=pixels,
            peaks=peaks,
            world_points=world_points,
            box=tuple(float(v) for v in box),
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

    def perform_plan(self, world: World) -> None:
        self.find_landmark_vertices()
        self.estimator = topdown22.Estimator(
            MODEL
            or FileLoader.get_path_to_file_in_ros_package(
                ros_pkg_name="robokudo_suturo",
                relative_path="weights/garment_keypoints_2fold",
            )
        )
        self.start_recording()
        wall = time.time()
        self.video.phase = "1. look at the T-shirt"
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
        self.video.phase = "2. neck middle onto hem middle"
        t_shirt = self.flat_t_shirt(world=world)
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
        self.video.phase = "3. look again"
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
        self.video.phase = "4. left hem corner over a half circle onto the right"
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
        self.video.phase = "5. done"
        self.execute_statechart(world, self.build_look)
        seen = self.see_keypoints(name="folded_twice")
        drawn = self.drawn_keypoints(seen=seen, title="after the second fold")
        cv2.imwrite(
            str(self.output / "folded_twice_keypoints.png"),
            cv2.cvtColor(drawn, cv2.COLOR_RGB2BGR),
        )
        self.simulation.step_simulation(__import__("datetime").timedelta(seconds=1.5))
        self.finish(wall=wall)

    def finish(self, *, wall: float) -> None:
        np.save(self.output / "cloth_end.npy", self.cloth_vertices())
        self.log["simulated_seconds"] = round(
            self.simulation.simulator.current_simulation_time, 1
        )
        self.log["wall_seconds"] = round(time.time() - wall, 1)
        self.log["video_frames"] = self.video.frames
        (self.output / "log.json").write_text(json.dumps(self.log, indent=1))
        self.video.close()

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
        # facing negative y, the robot's left is positive x
        return tuple(sorted(corners, key=lambda c: -c[0]))

    def viewing_pose(self, *, world: World) -> Pose2D:
        table = self.folding_table_pose.to_np()[:3, 3]
        return Pose2D.from_xy_yaw(
            x=float(table[0] + self.shirt_offset_along_table + self.viewing_shift_left),
            y=float(table[1] + self.folding_table_scale.y / 2 + self.viewing_distance),
            yaw=-math.pi / 2,
            reference_frame=world.root,
        )

    def build_look(self, context: StatechartContext) -> Statechart:
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms
        world = context.world
        table = self.folding_table_pose.to_np()[:3, 3]
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=[arm]),
                    PathPlanningNavigateAction(
                        planar_goal_pose=self.viewing_pose(world=world),
                        threshold=self.table_arrival_threshold,
                    ),
                    MoveTorsoAction(torso_state=TorsoState.HIGH),
                    RaiseArmOutOfView(arms=[arm]),
                    LookAtAction(
                        look_target=Pose.from_xyz_rpy(
                            x=float(table[0] + self.shirt_offset_along_table),
                            y=float(table[1] + 0.2),
                            z=self.folding_table_scale.z,
                            reference_frame=world.root,
                        )
                    ),
                ]
            )
        )
        return statechart

    def standing_across(
        self, *, point: NDArray[np.float64], distance: float, world: World
    ) -> Pose2D:
        """
        :return: Where the robot stands behind the table's near edge, `distance` out from
            it and level with `point` along it, facing the table.
        """
        edge_y = float(
            self.folding_table_pose.to_np()[1, 3] + self.folding_table_scale.y / 2
        )
        return Pose2D.from_xy_yaw(
            x=float(point[0]),
            y=edge_y + distance,
            yaw=-math.pi / 2,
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

        def hand(p: NDArray[np.float64], height: float, carrying: bool = False):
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
                position_threshold=node.position_threshold,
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
                    ParkArmsAction(arms=[arm]),
                    PathPlanningNavigateAction(
                        planar_goal_pose=standing,
                        threshold=self.table_arrival_threshold,
                    ),
                    SetGripperAction(
                        gripper_configuration=arm.end_effector.default_configuration(
                            GripperState.OPEN
                        )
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
