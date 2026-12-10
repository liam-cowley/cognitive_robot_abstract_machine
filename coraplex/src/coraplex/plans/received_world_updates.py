"""
Taking the world updates other processes send into a world a statechart controls, at
moments the statechart can take them in.
"""

from __future__ import annotations

from dataclasses import dataclass

from cramph.compiler import StatechartCompiler
from cramph.executor import StatechartExecutor, TickingExecutorExtension
from semantic_digital_twin.adapters.ros.world_synchronizer import WorldSynchronizer

# %% the extension


@dataclass(kw_only=True)
class ReceivedWorldUpdates(TickingExecutorExtension):
    """
    Applies the world updates other processes sent, which :attr:`world_synchronizer`
    holds back, before every tick: their state at once, and a change of the world's
    structure once the statechart holds still, compiling the statechart again against
    the changed world in the same step.
    """

    world_synchronizer: WorldSynchronizer
    """
    Receives the updates of the other processes, deferring them until applied here.
    """

    def before_tick(self, *, executor: StatechartExecutor) -> None:
        """
        :meth:`TickingExecutorExtension.before_tick`, applying the updates received
        since the last tick, the structure changes once the statechart holds still.
        """
        self.world_synchronizer.apply_missed_state_updates()
        if not self.world_synchronizer.has_buffered_model_modification:
            return
        compiler = executor.statechart.compiler
        compiler.when_held_still(
            step=lambda: self.apply_structure_changes(compiler=compiler)
        )

    def apply_structure_changes(self, *, compiler: StatechartCompiler) -> None:
        """
        Apply every received update, and compile the statechart again against the world
        they changed, before anything reads the world's state as compiled before.

        :param compiler: The compiler of the statechart controlling the world.
        """
        self.world_synchronizer.apply_missed_messages()
        compiler.compile()
