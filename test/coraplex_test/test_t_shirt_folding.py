"""
Tests of folding a T-shirt, worked out from where its landmarks lie.
"""

from __future__ import annotations

import json

import numpy
import pytest

from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.composite.folding import (
    AcrossLine,
    FoldMove,
    FoldStageAction,
    FoldTShirtAction,
    GarmentPoint,
    SleevesInBottomUpAction,
    SleevesInSideOverAction,
    TwoFoldAction,
)
from cramph.composites import Sequence
from cramph.context import ContextExtension
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import (
    Point3Dimensional,
    Pose3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.exceptions import (
    LandmarkPositionUnknown,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    TShirt,
    TShirtLandmark,
    TShirtLandmarkPosition,
)
from semantic_digital_twin.world import World

from ..plan_running import expand, run_plan, simulated_executor, statechart_of
from .conftest import left_or_only_arm, nodes_of_type

# %% a T-shirt lying spread out


@pytest.fixture
def t_shirt() -> TShirt:
    """
    :return: A T-shirt in a world of its own, none of its landmarks known.
    """
    world = World.create_with_root_body(root_body_name="root")
    with world.modify_world():
        return TShirt.create_with_new_body_in_world(name="t_shirt", world=world)


def spread_out(
    t_shirt: TShirt, *, hem_middle: Point3Dimensional, size: float = 1.0
) -> None:
    """
    Record all landmarks of `t_shirt` as lying spread out, its neck along the x-axis
    from its hem and its right side towards negative y.

    :param t_shirt: The T-shirt.
    :param hem_middle: Where the middle of its hem lies, in the world's root frame.
    :param size: How large the T-shirt is relative to an adult's, 0.68 m from its neck
        to its hem.
    """
    right_side = {
        TShirtLandmark.RIGHT_HEM: (0.0, -0.25),
        TShirtLandmark.RIGHT_ARMPIT: (0.45, -0.25),
        TShirtLandmark.RIGHT_SLEEVE_BOTTOM: (0.5, -0.45),
        TShirtLandmark.RIGHT_SLEEVE_TOP: (0.65, -0.4),
        TShirtLandmark.RIGHT_SHOULDER: (0.65, -0.25),
        TShirtLandmark.RIGHT_COLLAR: (0.68, -0.08),
    }
    mirrored = {
        TShirtLandmark(landmark.value.replace("right", "left")): (x, -y)
        for landmark, (x, y) in right_side.items()
    }
    with t_shirt._world.modify_world():
        t_shirt.update_landmark_positions(
            landmark_positions=[
                TShirtLandmarkPosition(
                    landmark=landmark,
                    position=hem_middle
                    + Vector3Dimensional(
                        size * x, size * y, 0.0, reference_frame=t_shirt._world.root
                    ),
                )
                for landmark, (x, y) in {**right_side, **mirrored}.items()
            ]
        )


@pytest.fixture
def spread_out_t_shirt(t_shirt: TShirt) -> TShirt:
    """
    :return: The T-shirt lying spread out with all its landmarks known, its hem middle
        at the origin.
    """
    spread_out(
        t_shirt,
        hem_middle=Point3Dimensional(
            0.0, 0.0, 0.0, reference_frame=t_shirt._world.root
        ),
    )
    return t_shirt


def landmark_point(t_shirt: TShirt, landmark: TShirtLandmark) -> numpy.ndarray:
    """
    :param t_shirt: A T-shirt whose landmark is known.
    :param landmark: The landmark.
    :return: Where the landmark lies, as x, y and z.
    """
    return t_shirt.landmark_position(landmark=landmark).position.to_np()[:3]


# %% points of a T-shirt


def test_the_neck_middle_lies_between_the_collar_points(
    spread_out_t_shirt: TShirt,
) -> None:
    """
    A point given by several landmarks lies midway between them.
    """
    expected = (
        landmark_point(spread_out_t_shirt, TShirtLandmark.LEFT_COLLAR)
        + landmark_point(spread_out_t_shirt, TShirtLandmark.RIGHT_COLLAR)
    ) / 2.0

    position = GarmentPoint.neck_middle.world_position(t_shirt=spread_out_t_shirt)

    assert numpy.allclose(position.to_np()[:3], expected)


# %% the two-fold


def test_the_two_fold_lays_the_neck_middle_onto_the_hem_middle(
    spread_out_t_shirt: TShirt,
) -> None:
    """
    The two-fold first lays the top down, the neck middle grasped and laid on the hem
    middle.
    """
    [top_down] = TwoFoldAction.stages[0].moves

    assert top_down.grasped == GarmentPoint.neck_middle
    assert numpy.allclose(
        top_down.target(t_shirt=spread_out_t_shirt).to_np()[:3],
        GarmentPoint.hem_middle.world_position(t_shirt=spread_out_t_shirt).to_np()[:3],
    )


def test_the_two_fold_lays_the_left_hem_corner_onto_the_right_one(
    spread_out_t_shirt: TShirt,
) -> None:
    """
    The second and last fold lays one side of the shirt onto the other.
    """
    [side_over] = TwoFoldAction.stages[1].moves

    assert len(TwoFoldAction.stages) == 2
    assert side_over.grasped == GarmentPoint.from_landmark(
        landmark=TShirtLandmark.LEFT_HEM
    )
    assert numpy.allclose(
        side_over.target(t_shirt=spread_out_t_shirt).to_np()[:3],
        landmark_point(spread_out_t_shirt, TShirtLandmark.RIGHT_HEM),
    )


# %% FoldNet's foldings


def test_folding_over_a_line_lays_a_point_on_its_mirror_image(
    spread_out_t_shirt: TShirt,
) -> None:
    """
    Folding over the line from the right shoulder to the right hem corner, which runs
    along y = -0.25, takes the right sleeve top from y = -0.4 to y = -0.1.
    """
    move = FoldMove(
        grasped=GarmentPoint.from_landmark(landmark=TShirtLandmark.RIGHT_SLEEVE_TOP),
        placement=AcrossLine(
            start=GarmentPoint.from_landmark(landmark=TShirtLandmark.RIGHT_SHOULDER),
            end=GarmentPoint.from_landmark(landmark=TShirtLandmark.RIGHT_HEM),
        ),
    )

    assert numpy.allclose(
        move.target(t_shirt=spread_out_t_shirt).to_np()[:3], [0.65, -0.1, 0.0]
    )


def test_folding_the_bottom_up_lays_the_hem_corners_onto_the_shoulders(
    spread_out_t_shirt: TShirt,
) -> None:
    """
    The last stage of :class:`SleevesInBottomUpAction` folds the shirt in half across
    its length, laying each hem corner where the shoulder above it lies.
    """
    right_hem, left_hem = SleevesInBottomUpAction.stages[-1].moves

    assert numpy.allclose(
        right_hem.target(t_shirt=spread_out_t_shirt).to_np()[:3],
        landmark_point(spread_out_t_shirt, TShirtLandmark.RIGHT_SHOULDER),
    )
    assert numpy.allclose(
        left_hem.target(t_shirt=spread_out_t_shirt).to_np()[:3],
        landmark_point(spread_out_t_shirt, TShirtLandmark.LEFT_SHOULDER),
    )


def test_folding_the_left_side_over_lays_it_onto_the_right_side(
    spread_out_t_shirt: TShirt,
) -> None:
    """
    The last stage of :class:`SleevesInSideOverAction` folds over the centre line,
    laying the left hem corner where the right one lies.
    """
    _, left_hem = SleevesInSideOverAction.stages[-1].moves

    assert left_hem.grasped == GarmentPoint.from_landmark(
        landmark=TShirtLandmark.LEFT_HEM
    )
    assert numpy.allclose(
        left_hem.target(t_shirt=spread_out_t_shirt).to_np()[:3],
        landmark_point(spread_out_t_shirt, TShirtLandmark.RIGHT_HEM),
    )


def test_a_fold_move_at_an_unknown_landmark_is_refused(t_shirt: TShirt) -> None:
    """
    Where a move lays a point cannot be worked out before its landmarks were seen.
    """
    [top_down] = TwoFoldAction.stages[0].moves

    with pytest.raises(LandmarkPositionUnknown):
        top_down.target(t_shirt=t_shirt)


# %% making the folds with a robot


@pytest.fixture
def hsr_at_t_shirt(
    hsr_apartment_context: tuple[World, HSRB, list[ContextExtension]],
) -> tuple[HSRB, TShirt, list[ContextExtension]]:
    """
    :return: An HSR in front of a T-shirt lying spread out at table height, its hem
        towards the robot, and the context extensions of its plans.
    """
    world, robot, extensions = hsr_apartment_context
    with world.modify_world():
        t_shirt = TShirt.create_with_new_body_in_world(name="t_shirt", world=world)
    spread_out(
        t_shirt,
        hem_middle=robot.root.global_pose.position
        + Vector3Dimensional(0.5, 0.0, 0.75, reference_frame=world.root),
    )
    return robot, t_shirt, extensions


def started_first_stage(
    robot: HSRB, t_shirt: TShirt, extensions: list[ContextExtension]
) -> FoldStageAction:
    """
    :return: The first stage of the two-fold in a compiled statechart of its own,
        started.
    """
    stage = FoldStageAction(
        t_shirt=t_shirt, arm=left_or_only_arm(robot), stage=TwoFoldAction.stages[0]
    )
    executor = simulated_executor(extensions)
    executor.compile(statechart=statechart_of(executor, Sequence(nodes=[stage])))
    stage.on_start()
    return stage


def grasp_position(robot: HSRB, tool_goal: Pose3Dimensional) -> numpy.ndarray:
    """
    :param robot: The robot whose gripper goes to `tool_goal`.
    :param tool_goal: A tool frame goal in the world's root frame.
    :return: Where the fingers meet at the goal, as x, y and z.
    """
    tool_P_grasp = left_or_only_arm(robot).end_effector.tool_P_grasp_when_closed.to_np()
    return (tool_goal.evaluate() @ tool_P_grasp.flatten())[:3]


def test_a_stage_pinches_the_grasped_point_and_lets_go_above_its_target(
    hsr_at_t_shirt: tuple[HSRB, TShirt, list[ContextExtension]],
) -> None:
    """
    The fingers close as far above the grasped point as they open above its target.
    """
    robot, t_shirt, extensions = hsr_at_t_shirt
    stage = started_first_stage(robot, t_shirt, extensions)
    [path] = stage._paths
    above_cloth = [0.0, 0.0, stage.motion.pinch_height]

    assert numpy.allclose(
        grasp_position(robot, path.pinch) - above_cloth,
        GarmentPoint.neck_middle.world_position(t_shirt=t_shirt).to_np()[:3],
    )
    assert numpy.allclose(
        grasp_position(robot, path.release) - above_cloth,
        GarmentPoint.hem_middle.world_position(t_shirt=t_shirt).to_np()[:3],
    )


def test_a_stage_carries_the_cloth_over_a_half_circle(
    hsr_at_t_shirt: tuple[HSRB, TShirt, list[ContextExtension]],
) -> None:
    """
    A small T-shirt is folded over a half circle: every waypoint is as far from the
    middle between the grasped point and its target as the two are, at the height the
    cloth was lifted to.
    """
    robot, t_shirt, extensions = hsr_at_t_shirt
    spread_out(
        t_shirt,
        hem_middle=GarmentPoint.hem_middle.world_position(t_shirt=t_shirt),
        size=0.45,
    )
    stage = started_first_stage(robot, t_shirt, extensions)
    [path] = stage._paths
    neck, hem = (
        point.world_position(t_shirt=t_shirt).to_np()[:3]
        for point in (GarmentPoint.neck_middle, GarmentPoint.hem_middle)
    )
    centre = (neck + hem) / 2
    centre[2] += stage.motion.pinch_height + stage.motion.lift_height
    waypoints = numpy.array([grasp_position(robot, goal) for goal in path.carry])

    assert numpy.allclose(
        numpy.linalg.norm(waypoints - centre, axis=1), numpy.linalg.norm(neck - hem) / 2
    )
    assert waypoints[:, 2].argmax() == len(waypoints) // 2


def test_a_stage_folding_a_large_t_shirt_raises_the_hand_no_higher_than_allowed(
    hsr_at_t_shirt: tuple[HSRB, TShirt, list[ContextExtension]],
) -> None:
    """
    The half circle over an adult's T-shirt would rise higher than the arc may, so the
    arc is flattened to that height.
    """
    robot, t_shirt, extensions = hsr_at_t_shirt
    stage = started_first_stage(robot, t_shirt, extensions)
    [path] = stage._paths
    heights = [grasp_position(robot, goal)[2] for goal in path.carry]

    assert max(heights) - heights[0] == pytest.approx(stage.motion.maximum_arc_height)


def test_a_stage_is_worked_out_from_where_the_landmarks_lie_when_it_starts(
    hsr_at_t_shirt: tuple[HSRB, TShirt, list[ContextExtension]],
) -> None:
    """
    A T-shirt that moved after the stage was planned is grasped where it lies now.
    """
    robot, t_shirt, extensions = hsr_at_t_shirt
    stage = started_first_stage(robot, t_shirt, extensions)
    [path] = stage._paths
    before = grasp_position(robot, path.pinch)
    moved_by = Vector3Dimensional(0.05, -0.1, 0.0, reference_frame=t_shirt._world.root)

    spread_out(
        t_shirt,
        hem_middle=GarmentPoint.hem_middle.world_position(t_shirt=t_shirt) + moved_by,
    )
    stage.on_start()

    assert numpy.allclose(
        grasp_position(robot, path.pinch) - before, moved_by.to_np()[:3]
    )


@pytest.mark.parametrize(
    "folding", [TwoFoldAction, SleevesInBottomUpAction, SleevesInSideOverAction]
)
def test_a_folding_makes_its_stages_in_order(
    hsr_at_t_shirt: tuple[HSRB, TShirt, list[ContextExtension]],
    folding: type[FoldTShirtAction],
) -> None:
    """
    A strategy is made of its stages, each folding the same T-shirt with the same arm.
    """
    robot, t_shirt, extensions = hsr_at_t_shirt
    action = expand(folding(t_shirt=t_shirt, arm=left_or_only_arm(robot)), extensions)

    stages = nodes_of_type(action, FoldStageAction)

    assert tuple(stage.stage for stage in stages) == folding.stages
    assert all(
        stage.t_shirt is t_shirt and stage.arm is left_or_only_arm(robot)
        for stage in stages
    )


@pytest.mark.parametrize(
    "folding", [TwoFoldAction, SleevesInBottomUpAction, SleevesInSideOverAction]
)
def test_the_hsr_makes_every_folding_of_an_adults_t_shirt(
    hsr_at_t_shirt: tuple[HSRB, TShirt, list[ContextExtension]],
    folding: type[FoldTShirtAction],
) -> None:
    """
    The HSR ends with its hand above where the last move lays its point.
    """
    robot, t_shirt, extensions = hsr_at_t_shirt
    action = folding(t_shirt=t_shirt, arm=left_or_only_arm(robot))

    run_plan(action, extensions)

    hand = t_shirt._world.transform(
        spatial_object=left_or_only_arm(robot).end_effector.tool_P_grasp_when_closed,
        target_frame=t_shirt._world.root,
    ).to_np()[:3]
    above_target = folding.stages[-1].moves[-1].target(t_shirt=t_shirt).to_np()[:3]
    above_target[2] += action.motion.approach_height
    assert (
        numpy.linalg.norm(hand - above_target)
        <= nodes_of_type(action, FoldStageAction)[-1].position_threshold
    )


def test_a_folding_sent_to_another_process_keeps_its_stages(
    hsr_at_t_shirt: tuple[HSRB, TShirt, list[ContextExtension]],
) -> None:
    """
    A process that receives an expanded folding knows what each stage does without
    expanding it again.
    """
    robot, t_shirt, extensions = hsr_at_t_shirt
    executor: KinematicallySimulatedPlanExecutor = simulated_executor(extensions)
    sent = statechart_of(
        executor, TwoFoldAction(t_shirt=t_shirt, arm=left_or_only_arm(robot))
    )

    received = Statechart.from_json(
        data=json.loads(json.dumps(sent.to_json())),
        context=executor.context,
        **WorldEntityWithIDKwargsTracker.from_world(
            world=t_shirt._world
        ).create_kwargs(),
    )

    stages = [node for node in received.nodes if isinstance(node, FoldStageAction)]
    assert tuple(stage.stage for stage in stages) == TwoFoldAction.stages
    assert all(len(stage.variable_poses) > 0 for stage in stages)
