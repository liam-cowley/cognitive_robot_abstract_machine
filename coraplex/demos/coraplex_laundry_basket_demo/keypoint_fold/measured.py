"""
What a fold cycle costs on the robot: joint and base travel, and the waits the simulated
clock leaves out.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


import mujoco
import numpy as np
from typing_extensions import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from coraplex.plans.executors import PlanExecutor
    from keypoint_fold_demo import KeypointFoldingDemonstration, SeenKeypoints
    from semantic_digital_twin.world import World


@dataclass(kw_only=True)
class CycleCost:
    """
    Records the robot's joints as it moves, and the wall time it would stand waiting
    for.
    """

    joints: list = field(default_factory=list)
    """
    The robot's joint positions, one row per recorded frame after its simulated time.
    """

    waits: list = field(default_factory=list)
    """
    Each wait: its kind, the simulated time it happened at and its wall time in seconds.
    """

    names: tuple[str, ...] = (
        "hsrb_omni_drive_x",
        "hsrb_omni_drive_y",
        "hsrb_omni_drive_yaw",
        "arm_lift_joint",
        "arm_flex_joint",
        "arm_roll_joint",
        "wrist_flex_joint",
        "wrist_roll_joint",
        "head_pan_joint",
        "head_tilt_joint",
        "hand_motor_joint",
    )
    """
    The joints to record.
    """

    nodes: int = 0
    """
    How many statechart nodes were compiled.
    """

    def record(self, *, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """
        Add the robot's joints and where its hand is now.
        """
        address = [
            model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in self.names
        ]
        tool = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "hand_gripper_tool_frame"
        )
        self.joints.append([float(data.time), *data.qpos[address], *data.xpos[tool]])

    def summary(self, *, start: float, end: float) -> dict[str, Any]:
        """:return: The travel, the waits and the duration between two simulated times."""
        rows = np.array(self.joints)
        rows = rows[(rows[:, 0] >= start) & (rows[:, 0] <= end)]
        steps = np.abs(np.diff(rows, axis=0))
        travel = dict(zip(self.names, steps[:, 1 : 1 + len(self.names)].sum(0)))
        waits = {}
        for kind, at, seconds in self.waits:
            if start <= at <= end:
                waits[kind] = waits.get(kind, 0.0) + seconds
        return {
            "motion_s": end - start,
            "waits_s": waits,
            "robot_cycle_s": end - start + sum(waits.values()),
            "base_m": float(np.hypot(steps[:, 1], steps[:, 2]).sum()),
            "turn_rad": float(travel["hsrb_omni_drive_yaw"]),
            "lift_m": float(travel["arm_lift_joint"]),
            "arm_rad": float(sum(travel[n] for n in self.names[4:8])),
            "head_rad": float(travel["head_pan_joint"] + travel["head_tilt_joint"]),
            "hand_m": float(
                np.linalg.norm(np.diff(rows[:, -3:], axis=0), axis=1).sum()
            ),
            "statechart_nodes": self.nodes,
        }


def install(demonstration: KeypointFoldingDemonstration) -> CycleCost:
    """
    Measure a demonstration: wraps its recording, its perception and the compiling of
    its statecharts.
    """
    cost = CycleCost()
    capture_start, see, create = (
        demonstration.start_recording,
        demonstration.see_keypoints,
        demonstration.create_executor,
    )

    def start_recording() -> None:
        """
        Start the video, and the joints with it.
        """
        capture_start()
        capture = demonstration.video.capture

        def capture_and_record(*, model: mujoco.MjModel, data: mujoco.MjData) -> None:
            """
            Capture the video's frame and the joints.
            """
            capture(model=model, data=data)
            cost.record(model=model, data=data)

        demonstration.video.capture = capture_and_record

    def now() -> float:
        """:return: The simulated time, in seconds."""
        return float(demonstration.simulation.simulator.current_simulation_time)

    def see_keypoints(*, name: str) -> SeenKeypoints:
        """:return: What the demonstration sees, the time it takes noted."""
        at, begin = now(), time.perf_counter()
        seen = see(name=name)
        cost.waits.append(("perception", at, time.perf_counter() - begin))
        return seen

    def create_executor(world: World) -> PlanExecutor:
        """:return: The demonstration's executor, noting how long it compiles."""
        begin = time.perf_counter()
        executor = create(world)
        compile_statechart = executor.compile

        def timed(*arguments: Any, **keywords: Any) -> Any:
            """:return: What compiling returns, the time it takes noted."""
            result = compile_statechart(*arguments, **keywords)
            cost.waits.append(("compiling motions", now(), time.perf_counter() - begin))
            cost.nodes += len(keywords["statechart"].nodes)
            return result

        executor.compile = timed
        return executor

    (
        demonstration.start_recording,
        demonstration.see_keypoints,
        demonstration.create_executor,
    ) = start_recording, see_keypoints, create_executor
    return cost
