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
        headless=True, executor_type=laundry_basket_demo.RealHSRBPlanExecutor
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
