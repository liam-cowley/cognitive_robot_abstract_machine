"""
Tests for taking the world updates of other processes into a world a statechart
controls, see :class:`~coraplex.plans.received_world_updates.ReceivedWorldUpdates`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from typing_extensions import Iterator

from coraplex.plans.received_world_updates import ReceivedWorldUpdates
from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.executor import StatechartExecutor, TickingExecutorExtension
from cramph.node import StatechartNode, SucceedsOnObservingTrue
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.adapters.ros.world_fetcher import (
    FetchWorldServer,
    join_shared_world,
)
from semantic_digital_twin.adapters.ros.world_synchronizer import WorldSynchronizer
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world import World

from ...semantic_digital_twin_test.test_ros.test_world_synchronizer import (
    wait_for_condition,
)

# %% a statechart running on a world another process changes


@dataclass(eq=False, repr=False, kw_only=True)
class KeepsRunning(SucceedsOnObservingTrue, StatechartNode):
    """
    A node that runs until the statechart is stopped, observing nothing.
    """

    def on_tick(self) -> ObservationStateValue | None:
        """
        Unlike :meth:`StatechartNode.on_tick`, observes nothing, so the node never ends.
        """
        return None


@dataclass(kw_only=True)
class RecompileCounting(TickingExecutorExtension):
    """
    Counts how often the statechart compiled again.
    """

    recompile_count: int = field(default=0, init=False)
    """
    How often the statechart compiled again since its first compile.
    """

    def after_recompile(self, *, executor: StatechartExecutor) -> None:
        """
        Counts the compile, on top of :meth:`TickingExecutorExtension.after_recompile`.
        """
        self.recompile_count += 1


@dataclass(kw_only=True)
class SharedWorlds:
    """
    A world a statechart controls, served to another process, and that process's copy.
    """

    controlled: World
    """
    The world the statechart controls, whose synchronizer defers what it receives.
    """

    synchronizer: WorldSynchronizer
    """
    The synchronizer of :attr:`controlled`.
    """

    copy: World
    """
    The other process's copy of :attr:`controlled`, kept in step with it.
    """


@pytest.fixture
def shared_worlds(rclpy_node) -> Iterator[SharedWorlds]:
    """
    :return: A served world and the copy another process joined it with.
    """
    controlled = World.create_with_root_body("map")
    synchronizer = WorldSynchronizer(
        node=rclpy_node, _world=controlled, defer_incoming_updates=True
    )
    server = FetchWorldServer(node=rclpy_node, world=controlled)
    copy = join_shared_world(rclpy_node)
    yield SharedWorlds(controlled=controlled, synchronizer=synchronizer, copy=copy)
    WorldSynchronizer.of_world(copy).close()
    server.close()
    synchronizer.close()


@dataclass(kw_only=True)
class RunningStatechart:
    """
    An executor running a statechart on the controlled world.
    """

    executor: StatechartExecutor
    """
    The executor, compiled and ticked once.
    """

    recompiles: RecompileCounting
    """
    Counts the recompiles of the statechart.
    """


@pytest.fixture
def running_statechart(shared_worlds: SharedWorlds) -> RunningStatechart:
    """
    :return: A statechart running on the controlled world, taking in what the copy
        changes through :class:`ReceivedWorldUpdates`.
    """
    recompiles = RecompileCounting()
    executor = StatechartExecutor(
        context=StatechartContext(world=shared_worlds.controlled),
        extensions=[
            ReceivedWorldUpdates(world_synchronizer=shared_worlds.synchronizer),
            recompiles,
        ],
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=KeepsRunning())
    executor.compile(statechart=statechart)
    executor.tick()
    return RunningStatechart(executor=executor, recompiles=recompiles)


def add_free_body(*, world: World, name: str) -> None:
    """
    Add a body called ``name`` to ``world``, hanging freely off its root.
    """
    BodySpecification(
        name=name, connection_specification=Connection6DoFSpecification()
    ).spawn(world)


def body_names(world: World) -> set[str]:
    """
    :return: The names of the bodies of ``world``.
    """
    return {body.name.name for body in world.bodies}


# %% changes of the world's structure


def test_a_structure_change_is_taken_in_before_a_tick_and_the_statechart_compiled_again(
    shared_worlds: SharedWorlds, running_statechart: RunningStatechart
) -> None:
    """
    A body another process added stays out of the controlled world until the next tick,
    which takes it in and compiles the statechart against the changed world.
    """
    add_free_body(world=shared_worlds.copy, name="belief")
    assert wait_for_condition(
        lambda: shared_worlds.synchronizer.has_buffered_model_modification
    )
    assert "belief" not in body_names(shared_worlds.controlled)

    running_statechart.executor.tick()

    assert "belief" in body_names(shared_worlds.controlled)
    assert running_statechart.recompiles.recompile_count == 1


# %% changes of the world's state


def test_a_state_change_is_taken_in_before_a_tick_without_compiling_again(
    shared_worlds: SharedWorlds, running_statechart: RunningStatechart
) -> None:
    """
    A pose another process gave a body reaches the controlled world on the next tick,
    and the statechart keeps its compile.
    """
    add_free_body(world=shared_worlds.copy, name="belief")
    assert wait_for_condition(
        lambda: shared_worlds.synchronizer.has_buffered_model_modification
    )
    running_statechart.executor.tick()
    [copied_belief] = shared_worlds.copy.get_bodies_by_name(name="belief")
    with shared_worlds.copy.modify_world():
        copied_belief.parent_connection.origin = (
            HomogeneousTransformationMatrix.from_xyz_rpy(
                x=1.5, reference_frame=shared_worlds.copy.root
            )
        )
    [belief] = shared_worlds.controlled.get_bodies_by_name(name="belief")
    assert wait_for_condition(
        lambda: len(shared_worlds.synchronizer.missed_messages) > 0
    )
    recompiles_before = running_statechart.recompiles.recompile_count

    running_statechart.executor.tick()

    assert float(belief.global_pose.x) == pytest.approx(1.5)
    assert running_statechart.recompiles.recompile_count == recompiles_before
