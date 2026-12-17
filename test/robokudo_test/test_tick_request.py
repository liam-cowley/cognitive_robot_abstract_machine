"""
The tree is ticked as soon as there is something to do, and a query that arrives early
is not mistaken for one still being answered.
"""

from __future__ import annotations

# %% imports
import threading
import time
from collections.abc import Iterator
from datetime import timedelta

import pytest
from py_trees.blackboard import Blackboard
from py_trees.common import Status
from robokudo_msgs.action import Query

from robokudo.annotators.core import ThreadedAnnotator
from robokudo.behaviours.action_server_checks import ActionServerPresentAndDone
from robokudo.identifier import BBIdentifier
from robokudo.tick_request import TickRequest

from .dataset.waiting_query_server import WaitingQueryServer

# %% mimics


class ThreadRecordingAnnotator(ThreadedAnnotator):
    """
    Records the thread each of its computations runs in.
    """

    def __init__(self) -> None:
        """
        Start without any recorded thread.
        """
        super().__init__(name="ThreadRecordingAnnotator")
        self.threads: list[int] = []
        """
        The identifier of the thread of each computation.
        """

    def warm_up(self) -> None:
        """
        Record the thread it runs in.
        """
        self.threads.append(threading.get_ident())

    def compute(self) -> Status:
        """
        Record the thread it runs in.
        """
        self.threads.append(threading.get_ident())
        return Status.SUCCESS


# %% fixtures


@pytest.fixture
def tick_request() -> Iterator[TickRequest]:
    """
    :return: The request a loop ticking the tree waits for.
    """
    tick_request = TickRequest()
    Blackboard().set(BBIdentifier.TICK_REQUEST, tick_request)
    yield tick_request
    Blackboard().unset(BBIdentifier.TICK_REQUEST)


# %% ticking


def test_a_finished_computation_requests_a_tick(tick_request: TickRequest) -> None:
    """
    The loop need not wait for its next regular tick once a computation is done.
    """
    annotator = ThreadRecordingAnnotator()
    annotator.initialise()

    assert annotator.update() == Status.RUNNING

    assert tick_request.requested.wait(timeout=5.0)
    assert annotator.update() == Status.SUCCESS


def test_waiting_ends_at_the_timeout_without_a_request() -> None:
    """
    Without a request the loop goes on ticking at its regular rate.
    """
    started = time.monotonic()

    TickRequest().wait_until_requested(timeout=timedelta(seconds=0.05))

    assert time.monotonic() - started >= 0.05


def test_every_computation_runs_in_the_thread_that_was_warmed_up() -> None:
    """
    What the GPU libraries prepared in a thread is there for every later computation.
    """
    annotator = ThreadRecordingAnnotator()
    annotator.setup()
    for _ in range(3):
        annotator.initialise()
        while annotator.update() == Status.RUNNING:
            time.sleep(0.001)

    assert len(annotator.threads) == 4
    assert len(set(annotator.threads)) == 1


# %% queries


@pytest.mark.parametrize(
    ("new_query", "expected"),
    [(Query.Goal(), Status.SUCCESS), (None, Status.RUNNING)],
)
def test_only_a_query_already_taken_up_is_waited_for(
    new_query: Query.Goal | None, expected: Status
) -> None:
    """
    A query that arrives before the pipeline is ready for it is taken up next, instead
    of the pipeline waiting forever for it to end.
    """
    blackboard = Blackboard()
    blackboard.set(
        BBIdentifier.QUERY_SERVER,
        WaitingQueryServer(query=Query.Goal(), new_query=new_query),
    )
    blackboard.set(BBIdentifier.QUERY_SERVER_IN_PIPELINE, True)

    assert ActionServerPresentAndDone().update() == expected

    blackboard.unset(BBIdentifier.QUERY_SERVER)
    blackboard.unset(BBIdentifier.QUERY_SERVER_IN_PIPELINE)
