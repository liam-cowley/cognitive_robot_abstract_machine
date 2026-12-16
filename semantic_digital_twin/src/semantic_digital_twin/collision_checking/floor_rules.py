"""
Collision rules about the floors a robot's base rolls on.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck
from semantic_digital_twin.collision_checking.collision_rules import AllowCollisionRule
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor

if TYPE_CHECKING:
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.world_entity import Body

# %% floors


@dataclass(kw_only=True)
class AllowCollisionWithFloors(AllowCollisionRule):
    """
    Allows collisions between :attr:`bodies_touching_floors` and every floor of the
    world, including the floors added after this rule.
    """

    bodies_touching_floors: list[Body]
    """
    The bodies that may touch the floors, such as the parts of a base that roll on them.
    """

    def _update(self, world: World) -> None:
        self.allowed_collision_pairs = {
            CollisionCheck.create_and_validate(body_a=body, body_b=floor_body)
            for floor in world.get_semantic_annotations_by_type(Floor)
            for floor_body in floor.bodies_with_collision
            for body in self.bodies_touching_floors
            if body.has_collision()
        }
