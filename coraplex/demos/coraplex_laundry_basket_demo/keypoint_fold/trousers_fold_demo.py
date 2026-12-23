"""
Folds trousers in three moves of one hand and slides them aside, with the motions of :mod:`fast_fold_demo`: each hem onto
the waistband, then the near side onto the far one. The legs go by their keypoints, the last fold by the outline.
Run with DEMO=trousers_fold_demo.py ./run.sh OUT
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

import measured
import topdown
import topdown22
from cramph.composites import Parallel
from cramph.node import StatechartNode
from fast_fold_demo import Do, FastFoldingDemonstration
from keypoint_fold_demo import SeenKeypoints
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import TShirt
from semantic_digital_twin.world import World

# %% what is known of the trousers


@dataclass(kw_only=True)
class TrousersPoints:
    """Where the points the robot grasps lie on the table: along it, and out towards the robot, in metres."""

    near_hem: NDArray[np.float64]
    """The middle of the hem nearer to the robot."""
    far_hem: NDArray[np.float64]
    """The middle of the other hem."""
    to_waistband: NDArray[np.float64]
    """From a hem to where it is laid on the waistband."""
    near_side: NDArray[np.float64]
    """Where the side towards the robot is grasped once both legs are folded."""
    far_side: NDArray[np.float64]
    """Where the near side is laid."""
    middle: NDArray[np.float64]
    """The middle of the trousers as they lie now, which the detected box has to cover."""

    @property
    def hem(self) -> NDArray[np.float64]:
        """The point the detected box is chosen by, which :meth:`garment_box` takes 8 cm farther out."""
        return self.middle - np.array([0.0, 0.08])


# %% the demonstration


@dataclass(kw_only=True)
class TrousersFoldingDemonstration(FastFoldingDemonstration):
    """Folds trousers lying along the table, their legs towards the robot's left, to a quarter of their size."""

    postures_file: str = "trousers_fold_postures.json"
    subdivisions: int = 1
    """Not 0, so that the cloth's file is the one :meth:`subdivided_t_shirt_file` names."""
    shirt_offset_along_table: float = 0.24
    """How far along the table the middle of the trousers lies."""
    offset_out: float = 0.13
    """How far out from the table's middle line the middle of the trousers lies."""
    half_length: float = 0.21
    """Half the length of the trousers, in metres."""
    half_width: float = 0.118
    """Half the width of the trousers, in metres."""
    waist_middle_height: float = 0.055
    """Where the middle of the trousers' length lies in their file, scaled, in metres."""
    leg_distance: float = 0.158
    """How far the middles of the two hems lie apart, in metres."""
    garment_detection_threshold: float = 0.01
    """Low, since the detector is not sure of trousers in the simulation's plain colors."""
    least_keypoint_confidence: float = 0.3
    """The least confidence a hem's keypoints need to be believed."""
    side_lift: float = 0.0
    """How high the near side is lifted before it is carried over, in metres."""
    side_height_share: float = 0.7
    """How high the hand rises over the last fold, as a share of the half circle's radius."""
    side_landing_short: float = 0.02
    """How far before the far side the near one is laid down, in metres."""
    leg_landing_short: float = 0.02
    """How far before the waistband a hem is laid down, in metres."""
    garment_prompts: tuple[str, ...] = (
        "trousers",
        "pants",
        "jeans",
        "garment",
        "laundry",
        "clothing",
        "cloth",
        "a crumpled blue cloth",
        "blue trousers",
    )
    """The texts RoboKudo's open-vocabulary detector looks for the trousers by."""

    @property
    def flat_t_shirt_pose(self) -> HomogeneousTransformationMatrix:
        """The trousers' file has the waistband up its y-axis, which here points along the table to the robot's right."""
        return self.folding_table_pose @ HomogeneousTransformationMatrix.from_xyz_rpy(
            x=self.shirt_offset_along_table
            + self.laid_out_shift
            + self.waist_middle_height * self.t_shirt_scale,
            y=self.offset_out,
            z=self.folding_table_scale.z + self.t_shirt_lift_above_table,
            yaw=math.pi / 2 + math.radians(self.laid_out_turn),
        )

    def subdivided_t_shirt_file(self) -> Path:
        """:return: The trousers' file."""
        return Path(__file__).parent / "trousers.obj"

    @property
    def expected_points(self) -> TrousersPoints:
        """Where the points of the trousers lie when they are laid out as expected."""
        along, out = self.shirt_offset_along_table, self.offset_out
        reach = self.half_length - self.edge_grip
        folded_along = along - self.half_length / 2
        return TrousersPoints(
            near_hem=np.array([along + reach, out + self.leg_distance / 2]),
            far_hem=np.array([along + reach, out - self.leg_distance / 2]),
            to_waistband=np.array([self.leg_landing_short - 2 * reach, 0.0]),
            near_side=np.array([folded_along, out + self.half_width - self.edge_grip]),
            far_side=np.array([folded_along, out - self.half_width + self.edge_grip]),
            middle=np.array([along - self.half_length / 2, out]),
        )

    # %% the camera

    def see(self, *, name: str) -> SeenKeypoints:
        """:return: What the camera sees now, noted with how confident the model is of every keypoint."""
        seen = self.see_keypoints(name=name)
        self.seen[name] = seen
        self.log[f"{name}_keypoint_peaks"] = dict(
            zip(topdown22.NAMES, np.round(seen.peaks, 2).tolist())
        )
        return seen

    def hem_middles(self, *, seen: SeenKeypoints) -> list[NDArray[np.float64]]:
        """:return: The middle of each hem whose corners the keypoint model is confident of, 1 cm inside it."""
        middles = []
        for side in ("left", "right"):
            corners = [
                topdown22.NAMES.index(f"hem_{side}_{corner}")
                for corner in ("outer", "inner")
            ]
            if seen.peaks[corners].min() < self.least_keypoint_confidence:
                continue
            middle = np.mean(
                [
                    self.on_table_top_behind(point=seen.world_points[corner])
                    for corner in corners
                ],
                axis=0,
            )
            middles.append(middle - np.array([self.edge_grip, 0.0]))
        return middles

    def look_for_hems(self, *, name: str, far_only: bool = False) -> StatechartNode:
        """:return: A node updating where the hems lie, each from the one seen nearest to where it was."""

        def find() -> None:
            """Update :attr:`points` from the camera's current image."""
            middles = self.hem_middles(seen=self.see(name=name))
            self.log[f"{name}_hems"] = str(middles)
            for hem in ("far_hem",) if far_only else ("near_hem", "far_hem"):
                known = getattr(self.points, hem)
                near_known = [
                    middle
                    for middle in middles
                    if np.linalg.norm(middle - known) < self.leg_distance / 2
                ]
                if near_known:
                    setattr(self.points, hem, near_known[0])

        return Do(work=find, clock=lambda: self.clock)

    def look_for_sides(self, *, name: str) -> StatechartNode:
        """:return: A node updating where the near and the far side of the trousers lie, off their outline."""

        def find() -> None:
            """Update :attr:`points` from the camera's current image."""
            seen = self.see(name=name)
            table_T_world = self.folding_table_pose.inverse().to_np()
            table_points = (
                seen.image_points_world @ table_T_world[:3, :3].T + table_T_world[:3, 3]
            )
            table_points[..., 2] -= self.folding_table_scale.z
            found = self.edge_detector.find_edges(
                cloth=self.edge_detector.cloth_mask(image=seen.image, box=seen.box),
                depth=seen.depth,
                table_points=table_points,
            )
            out = np.array([0.0, 1.0])
            near = found and found.side_point(direction=out)
            far = found and found.side_point(direction=-out)
            self.log[f"{name}_sides"] = [str(near), str(far)]
            if near is None or far is None:
                return
            if np.linalg.norm(near - self.points.near_side) > self.largest_slip:
                return
            self.points.near_side = near - self.edge_grip * out
            self.points.far_side = far + self.edge_grip * out

        return Do(work=find, clock=lambda: self.clock)

    # %% the cycle

    def cycle(
        self, *, world: World, arm: Arm, t_shirt: TShirt, number: int
    ) -> list[StatechartNode]:
        """:return: The steps folding the trousers and sliding them aside."""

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

        def fold(
            start: str,
            end: str,
            from_point: Callable[[], NDArray[np.float64]],
            to_point: Callable[[], NDArray[np.float64]],
            lift: float,
            height_share: float,
        ) -> list[StatechartNode]:
            """:return: The steps taking the cloth at one point over onto another."""
            return [
                *self.pinch(
                    move=move, arm=arm, t_shirt=t_shirt, posture=start, at=from_point
                ),
                *self.carry(
                    move=move,
                    start=start,
                    end=end,
                    from_point=from_point,
                    to_point=to_point,
                    lift=lift,
                    height_share=height_share,
                ),
            ]

        def fingers(tolerance: float | None = None) -> StatechartNode:
            """:return: The fingers opening as far as to grasp cloth."""
            return self.fingers(
                arm=arm, opening=self.grasp_opening, tolerance=tolerance
            )

        def let_go() -> StatechartNode:
            """:return: The fingers opening until the cloth is free."""
            return fingers(tolerance=self.cloth_free_tolerance)

        def aside() -> NDArray[np.float64]:
            """:return: Where the folded trousers are slid to."""
            return self.points.far_side - np.array([self.slide, 0.0])

        passing, travel = self.passing_tolerance, self.travel_speed
        low = (self.second_corner_lift, self.second_arc_height_share)
        return [
            Do(
                work=lambda: setattr(self, "points", self.expected_points),
                clock=lambda: self.clock,
                takes_time=False,
            ),
            self.note(f"{number}. near hem onto the waistband"),
            Parallel(
                nodes=[
                    self.look_for_hems(name=f"spread_{number}"),
                    move(
                        "above near leg",
                        lambda: self.points.near_hem,
                        self.clearance,
                        travel,
                        passing,
                    ),
                    fingers(),
                ]
            ),
            *fold(
                "near leg",
                "near waist",
                lambda: self.points.near_hem,
                lambda: self.points.near_hem + self.points.to_waistband,
                *low,
            ),
            let_go(),
            Parallel(
                nodes=[
                    move("look", lambda: self.points.far_hem, 0.12, travel, 0.03),
                    fingers(),
                    self.head_on_t_shirt(world=world, past_the_arm=True),
                ]
            ),
            self.note(f"{number}. far hem onto the waistband"),
            Parallel(
                nodes=[
                    self.look_for_hems(name=f"one_leg_folded_{number}", far_only=True),
                    move("far leg", lambda: self.points.far_hem, 0.05, travel, passing),
                ]
            ),
            *fold(
                "far leg",
                "far waist",
                lambda: self.points.far_hem,
                lambda: self.points.far_hem + self.points.to_waistband,
                *low,
            ),
            let_go(),
            Parallel(
                nodes=[
                    move(
                        "look at sides",
                        lambda: self.points.near_side + np.array([0.19, -0.05]),
                        0.14,
                        travel,
                        0.03,
                    ),
                    fingers(),
                    self.head_on_t_shirt(world=world, past_the_arm=True),
                ]
            ),
            self.note(f"{number}. near side onto the far side"),
            Parallel(
                nodes=[
                    self.look_for_sides(name=f"legs_folded_{number}"),
                    move("side", lambda: self.points.near_side, 0.06, travel, passing),
                ]
            ),
            *fold(
                "side",
                "far side",
                lambda: self.points.near_side,
                lambda: self.points.far_side + np.array([0.0, self.side_landing_short]),
                self.side_lift,
                self.side_height_share,
            ),
            self.note(f"{number}. slide aside"),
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
                    move("up", aside, 0.12, travel, passing),
                    fingers(),
                    self.head_on_t_shirt(world=world),
                ]
            ),
            Do(
                work=lambda: (
                    np.save(
                        self.output / f"folded_{number}.npy", self.cloth_vertices()
                    ),
                    self.lay_out_next_t_shirt(),
                ),
                clock=lambda: self.clock,
                takes_time=False,
            ),
            self.note(f"{number}. done, the next trousers lie ready"),
        ]

    def find_landmark_vertices(self) -> None:
        """The trousers have none of the T-shirt's landmarks."""


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    topdown.configure(576, 432)
    topdown.decode = topdown22.decode_dark
    demo = TrousersFoldingDemonstration(
        headless=True,
        output=out,
        mode="fold",
        self_collision=True,
        **json.loads(os.environ.get("SETTINGS", "{}")),
    )
    cost = measured.install(demo)
    try:
        demo.run()
    finally:
        np.save(out / "joints.npy", np.array(cost.joints))
        (out / "log.json").write_text(json.dumps(demo.log, indent=1, default=str))
