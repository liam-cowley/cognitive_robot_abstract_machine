"""
Tests of the distances the HSRB's collision rules keep its bodies from the environment.
"""

from __future__ import annotations

import pytest

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.hsrb import HSRBBaseBody
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Sphere
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% the base's bumpers


@pytest.fixture
def hsr_world_with_obstacle(hsr_world_copy: World) -> tuple[World, Body]:
    """
    :return: The HSRB's world with a sphere beside the robot, and that sphere.
    """
    with hsr_world_copy.modify_world():
        obstacle = Body(
            name=PrefixedName("obstacle"),
            collision=ShapeCollection([Sphere(radius=0.1)]),
        )
        hsr_world_copy.add_connection(FixedConnection(hsr_world_copy.root, obstacle))
    hsr_world_copy.collision_manager.update_collision_matrix()
    return hsr_world_copy, obstacle


@pytest.mark.parametrize(
    "bumper", [HSRBBaseBody.FRONT_BUMPER, HSRBBaseBody.BACK_BUMPER]
)
def test_a_bumper_keeps_the_clearance_of_the_base(
    hsr_world_with_obstacle: tuple[World, Body], bumper: HSRBBaseBody
) -> None:
    """
    The bumpers stick out of the base, so the base pushes things with them: they keep
    the environment as far away as the base itself does.
    """
    world, obstacle = hsr_world_with_obstacle
    collision_manager = world.collision_manager
    base_body = world.get_body_by_name(HSRBBaseBody.BASE)
    bumper_body = world.get_body_by_name(bumper)

    assert collision_manager.get_buffer_zone_distance(
        bumper_body, obstacle
    ) == collision_manager.get_buffer_zone_distance(base_body, obstacle)
    assert collision_manager.get_violated_distance(
        bumper_body, obstacle
    ) == collision_manager.get_violated_distance(base_body, obstacle)
