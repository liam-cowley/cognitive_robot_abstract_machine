"""
Tests for the HSR lifting the top T-shirt out of a laundry basket in MuJoCo, held by
friction alone.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest

from coraplex.perception import LaundryGraspPerception
from coraplex.plans.executors import RealRobotPlanExecutor
from coraplex.robot_plans.actions.core.robot_body import (
    ParkArmsAction,
    SetGripperAction,
)
from cramph.composites import StatementNode
from cramph.world_modification_nodes import MoveBranch
from giskardpy.motion_statechart.ros2_nodes.force_torque_monitor import (
    AverageForceLimit,
)
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    LaundryBasket,
)

from ..pytest_environment import runs_in_continuous_integration

pytestmark = [
    pytest.mark.skipif(
        not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
    ),
    pytest.mark.skipif(
        not HSRB.is_description_installed(),
        reason="The description of the HSR is not installed",
    ),
]

# %% the demo, loaded from its folder


@pytest.fixture(scope="module")
def laundry_basket_demo() -> ModuleType:
    """
    The laundry basket demo's ``demo`` module, its folder put on the path for the
    modules it imports.
    """
    folder = (
        Path(__file__).parents[2]
        / "coraplex"
        / "demos"
        / "coraplex_laundry_basket_demo"
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        specification = importlib.util.spec_from_file_location(
            "laundry_basket_demo", folder / "demo.py"
        )
        module = importlib.util.module_from_spec(specification)
        patch.setitem(sys.modules, specification.name, module)
        specification.loader.exec_module(module)
    return module


# %% lifting the top T-shirt


def test_only_the_top_t_shirt_is_lifted_out_of_the_basket(laundry_basket_demo):
    """
    The highest point of the laundry lies on the top T-shirt, which is lifted by the
    lift height, while the T-shirts below it stay in the basket.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)

    world = demonstration.run()

    for t_shirt in demonstration.t_shirts:
        start = (demonstration.basket_pose @ t_shirt.basket_T_t_shirt).to_np()[:3, 3]
        end = world.get_body_by_name(t_shirt.name).global_transform.to_np()[:3, 3]
        expected_rise = (
            demonstration.lift_height
            if t_shirt.name == laundry_basket_demo.SceneBody.TOP_T_SHIRT
            else 0.0
        )
        assert list(end) == pytest.approx(
            [start[0], start[1], start[2] + expected_rise], abs=0.02
        )


# %% standing in front of the basket


@pytest.mark.parametrize(
    "robot_x, robot_y", [(3.5, 2.4), (3.3, 3.4)], ids=["behind", "diagonal"]
)
def test_the_robot_stands_between_the_basket_and_where_it_starts_facing_the_basket(
    laundry_basket_demo, robot_x, robot_y
):
    """
    The standing pose lies the standing distance from the middle of the basket towards
    the robot's base, turned to face the basket, whichever way the basket is turned.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True,
        robot_start_pose=HomogeneousTransformationMatrix.from_xyz_rpy(
            x=robot_x, y=robot_y
        ),
    )
    world = demonstration.build_simulated_world()
    [basket] = world.get_semantic_annotations_by_type(LaundryBasket)
    [robot] = world.get_semantic_annotations_by_type(HSRB)
    basket_position = basket.root.global_pose
    base_position = robot.mobile_base.root.global_pose
    towards_robot_x = float(base_position.x) - float(basket_position.x)
    towards_robot_y = float(base_position.y) - float(basket_position.y)
    length = math.hypot(towards_robot_x, towards_robot_y)

    standing_pose = demonstration.standing_pose(basket=basket, robot=robot)

    distance = demonstration.standing_distance
    assert [
        float(standing_pose.x),
        float(standing_pose.y),
        float(standing_pose.yaw),
    ] == pytest.approx(
        [
            float(basket_position.x) + distance * towards_robot_x / length,
            float(basket_position.y) + distance * towards_robot_y / length,
            math.atan2(-towards_robot_y, -towards_robot_x),
        ]
    )


# %% the scene of a real run


def test_a_real_run_takes_the_basket_from_robokudo_instead_of_the_scene(
    laundry_basket_demo,
):
    """
    The basket of a real run is the one RoboKudo's doing-laundry engine records, so the
    scene merged into the controller's world holds none.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, executor_type=RealRobotPlanExecutor
    )

    scene = demonstration.build_scene()

    assert scene.get_semantic_annotations_by_type(LaundryBasket) == []
    assert demonstration.is_scene_populated(scene)


# %% searching for the basket


def test_the_basket_is_searched_for_as_often_as_configured(laundry_basket_demo):
    """
    Each attempt resets the search, so the search is called off after one reset fewer
    than the attempts it is allowed, and the run keeps the search to read the basket it
    found.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, basket_search_attempts=3
    )

    search = demonstration.build_basket_search()

    assert search.task is demonstration.basket_search
    assert search.stop_retry_monitor.node is search.task
    assert search.stop_retry_monitor.target == demonstration.basket_search_attempts - 1


# %% lifting a single T-shirt


def test_each_lift_lets_go_of_the_laundry_first_and_weighs_it_last(
    laundry_basket_demo,
):
    """
    An attempt lets go of what the attempt before lifted and puts the laundry back into
    the basket before it perceives, and weighs what it lifted on the wrist's compensated
    wrench against the configured limit.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, lifted_weight_limit=2.0
    )
    world = demonstration.build_simulated_world()
    [basket] = world.get_semantic_annotations_by_type(LaundryBasket)
    [hsrb] = world.get_semantic_annotations_by_type(HSRB)
    [arm] = hsrb.all_arms
    laundry = basket.laundry

    lift = demonstration.build_single_t_shirt_lift(basket=basket, arm=arm)

    steps = lift.task.nodes
    assert [type(step) for step in steps] == [
        SetGripperAction,
        MoveBranch,
        ParkArmsAction,
        LaundryGraspPerception,
        StatementNode,
        AverageForceLimit,
    ]
    _, putting_back, *_, weighing = steps
    assert putting_back.branch_root is laundry.root
    assert putting_back.new_parent is basket.root
    assert weighing.topic_name == HSRB.wrist_wrench_compensation.compensated_topic_name
    assert weighing.force_limit == demonstration.lifted_weight_limit


def test_a_single_t_shirt_is_lifted_as_often_as_configured(laundry_basket_demo):
    """
    Each attempt resets the lift, so the lifting is called off after one reset fewer
    than the attempts it is allowed.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, pick_up_attempts=4
    )
    world = demonstration.build_simulated_world()
    [basket] = world.get_semantic_annotations_by_type(LaundryBasket)
    [hsrb] = world.get_semantic_annotations_by_type(HSRB)
    [arm] = hsrb.all_arms

    lift = demonstration.build_single_t_shirt_lift(basket=basket, arm=arm)

    assert lift.stop_retry_monitor.node is lift.task
    assert lift.stop_retry_monitor.target == demonstration.pick_up_attempts - 1
