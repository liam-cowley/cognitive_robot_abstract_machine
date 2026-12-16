"""
Tests of the collision rule about the floors a robot's base rolls on.
"""

from __future__ import annotations

import pytest

from krrood.adapters.json_serializer import from_json, to_json
from krrood_spatial_math.spatial_types import Point3
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.collision_checking.floor_rules import (
    AllowCollisionWithFloors,
)
from semantic_digital_twin.robots.hsrb import HSRB, HSRBBaseBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

# %% fixtures


@pytest.fixture
def floor_added_below_hsr(hsr_world_copy: World) -> Floor:
    """
    A floor below the HSR, added once the robot is set up, as a controller's world
    receives the scene of a plan.
    """
    with hsr_world_copy.modify_world():
        floor = Floor.create_with_new_body_from_polytope_in_world(
            name="floor",
            world=hsr_world_copy,
            floor_polytope=[
                Point3(-1, -1, 0),
                Point3(-1, 1, 0),
                Point3(1, 1, 0),
                Point3(1, -1, 0),
            ],
        )
    hsr_world_copy.collision_manager.update_collision_matrix()
    return floor


def checked_partners(world: World, body: Body) -> set[Body]:
    """
    :return: The bodies collision avoidance keeps `body` away from.
    """
    partners = set()
    for check in world.collision_manager.collision_matrix.collision_checks:
        if check.body_a == body:
            partners.add(check.body_b)
        if check.body_b == body:
            partners.add(check.body_a)
    return partners


# %% floors


@pytest.mark.parametrize("base_body", list(HSRBBaseBody))
def test_the_hsr_base_may_touch_a_floor_added_after_it(
    hsr_world_copy: World, floor_added_below_hsr: Floor, base_body: HSRBBaseBody
) -> None:
    """
    The base rolls on the floor, so collision avoidance never keeps a body of the base
    away from it, also when the floor came after the robot.
    """
    body = hsr_world_copy.get_body_by_name(base_body)

    assert floor_added_below_hsr.root not in checked_partners(hsr_world_copy, body)


def test_the_hsr_hand_keeps_away_from_the_floor(
    hsr_world_copy: World, floor_added_below_hsr: Floor
) -> None:
    """
    Only the base may touch the floor: the hand is still kept away from it.
    """
    [hsrb] = hsr_world_copy.get_semantic_annotations_by_type(HSRB)
    hand_bodies = hsrb.end_effector.bodies_with_collision

    assert all(
        floor_added_below_hsr.root in checked_partners(hsr_world_copy, hand_body)
        for hand_body in hand_bodies
    )
    assert hand_bodies != []


def test_the_floor_rule_equals_its_json_copy(
    hsr_world_copy: World, floor_added_below_hsr: Floor
) -> None:
    """
    A controller receives the world with its collision rules as JSON, so the rule
    reaches it naming the same bodies.
    """
    [rule] = [
        rule
        for rule in hsr_world_copy.collision_manager.ignore_collision_rules
        if isinstance(rule, AllowCollisionWithFloors)
    ]
    tracker = WorldEntityWithIDKwargsTracker.from_world(hsr_world_copy)

    copied_rule = from_json(to_json(rule), **tracker.create_kwargs())

    assert copied_rule == rule
