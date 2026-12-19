"""
A robot opens the door of the washing machine in the kitchen environment, simulated in
MuJoCo.

Run it from this folder::

    python washing_machine_demo.py
"""

from __future__ import annotations

from dataclasses import dataclass, field

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.core.container import OpenAction
from coraplex.robot_plans.actions.core.navigation import PathPlanningNavigateAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.context import ContextExtension, StatechartContext
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import (
    Pose,
    Pose2D,
    RotationMatrix,
    Vector3,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.predefined_maps.kitchen_environment import (
    KitchenEnvironment,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Door,
    WashingMachine,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World

# %% opening the door


@dataclass(kw_only=True)
class WashingMachineDoorOpening:
    """
    How a robot opens the door of a washing machine: it drives in front of the machine
    and reaches over the rim of the door ring at its grip recess, the fingers closing
    across the ring so one of them ends up behind the door, and swings the door open.
    """

    standing_distance: float = 0.9
    """
    How far in front of the centre of the washing machine's footprint the robot's base
    stops, facing the machine, in meters.
    """

    opened_door_angle: float = 1.6
    """
    How far the door is swung open, in radians: about a right angle, which clears the
    opening of the drum, as the hand holding the ring cannot follow the door to its
    limit.
    """

    def door_ring_grasp(self, *, door: Door) -> GraspCandidate:
        """
        :param door: The door of the washing machine.
        :return: The grasp reaching over the rim of the door ring at its grip recess,
            closing across the ring.
        """
        handle = door.handle.root
        return GraspCandidate(
            door.handle,
            Pose(
                orientation=RotationMatrix.from_vectors(
                    x=Vector3(0, 0, -1, reference_frame=handle),
                    y=Vector3(1, 0, 0, reference_frame=handle),
                ).quaternion,
                reference_frame=handle,
            ),
        )

    def build_door_opening(
        self, *, washing_machine: WashingMachine, robot: AbstractRobot
    ) -> Sequence:
        """
        :param washing_machine: The washing machine whose door is opened.
        :param robot: The robot opening it.
        :return: A node parking the arms, driving in front of the washing machine
            around what stands in the way, opening its door with the arm whose wrist is
            closest to the door handle, and parking the arms again.
        """
        world = washing_machine._world
        [door] = washing_machine.doors
        world_P_handle = door.handle.root.global_pose.position
        arm = min(
            robot.all_arms,
            key=lambda arm: float(
                arm.tip.global_pose.position.euclidean_distance(world_P_handle)
            ),
        )
        standing_pose = world.transform(
            Pose.from_xyz_rpy(
                x=-self.standing_distance, reference_frame=washing_machine.root
            ),
            world.root,
        )
        return Sequence(
            nodes=[
                ParkArmsAction(arms=robot.all_arms),
                PathPlanningNavigateAction(
                    planar_goal_pose=Pose2D.from_pose(standing_pose)
                ),
                OpenAction(
                    grasp_candidate=self.door_ring_grasp(door=door),
                    arm=arm,
                    opened_joint_position=self.opened_door_angle,
                ),
                ParkArmsAction(arms=robot.all_arms),
            ]
        )


# %% demonstration


@dataclass(kw_only=True)
class LaundryDemonstration(RobotDemonstration):
    """
    The robot drives to the washing machine and opens its cracked open door by reaching
    behind it.
    """

    door_crack_angle: float = 0.2
    """
    How far the door of the washing machine stands open when the run starts, in radians:

    wide enough for a finger to fit behind the door at its grip recess.
    """

    door_opening: WashingMachineDoorOpening = field(
        default_factory=WashingMachineDoorOpening
    )
    """
    How the robot opens the door.
    """

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=KitchenEnvironment())

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(self.used_robot)

    def is_scene_populated(self, world: World) -> bool:
        return bool(world.get_semantic_annotations_by_type(WashingMachine))

    def populate_scene(self, world: World) -> None:
        """
        Crack the door of the washing machine open by :attr:`door_crack_angle`.
        """
        [washing_machine] = world.get_semantic_annotations_by_type(WashingMachine)
        [door] = washing_machine.doors
        door.root.parent_connection.position = self.door_crack_angle

    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        return [
            RobotAccess(
                robot=world.get_semantic_annotations_by_type(self.used_robot)[0]
            )
        ]

    def build_statechart(self, context: StatechartContext) -> Statechart:
        """
        Open the door of the washing machine, see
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


# %% running it


def main() -> None:
    """
    Run the demonstration.
    """
    LaundryDemonstration(
        used_robot=HSRB, executor_type=PhysicallySimulatedPlanExecutor
    ).run()


if __name__ == "__main__":
    main()
