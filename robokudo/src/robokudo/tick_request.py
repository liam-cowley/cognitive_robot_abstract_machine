"""
Asking for the next tick of the behaviour tree as soon as there is something to do.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field
from datetime import timedelta
from threading import Event

from py_trees.blackboard import Blackboard

from robokudo.identifier import BBIdentifier

# %% the request


@dataclass(kw_only=True)
class TickRequest:
    """
    Wakes the loop ticking the behaviour tree before its next regular tick is due.
    """

    requested: Event = field(default_factory=Event)
    """
    Whether a tick was requested since the loop last woke up.
    """

    @classmethod
    def from_blackboard(cls) -> TickRequest | None:
        """
        :return: The request the loop ticking the tree waits for, or ``None`` if no loop
            waits for one.
        """
        blackboard = Blackboard()
        if not blackboard.exists(BBIdentifier.TICK_REQUEST):
            return None
        return blackboard.get(BBIdentifier.TICK_REQUEST)

    @classmethod
    def request_tick(cls) -> None:
        """
        Ask the loop ticking the tree, if there is one, for a tick right away.
        """
        tick_request = cls.from_blackboard()
        if tick_request is not None:
            tick_request.requested.set()

    def wait_until_requested(self, *, timeout: timedelta) -> None:
        """
        Return once a tick is requested, at the latest after a time.

        :param timeout: The longest to wait.
        """
        self.requested.wait(timeout=max(timeout.total_seconds(), 0.0))
        self.requested.clear()
