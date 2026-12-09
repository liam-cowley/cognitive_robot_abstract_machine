"""
Records of the exceptions a running analysis engine failed with, made while the
variables of every frame of their stack still exist.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass
from datetime import datetime
from traceback import TracebackException, walk_tb

from py_trees.behaviour import Behaviour

# %% Origin


@dataclass(frozen=True, kw_only=True)
class FailureOrigin:
    """
    Where an exception was raised; failures with the same origin are the same failure
    happening again.
    """

    exception_type: str
    """
    The qualified name of the type of the exception.
    """

    file_name: str | None
    """
    The source file of the innermost frame of the stack; None for an exception that was
    never raised.
    """

    line_number: int | None
    """
    The line of :attr:`file_name` that raised; None for an exception that was never
    raised.
    """


# %% Record


@dataclass(kw_only=True)
class FailureRecord:
    """
    An exception a running analysis engine failed with, with the variables of every
    frame of its stack written out.
    """

    time_of_failure: datetime
    """
    When the failure was recorded.
    """

    origin: FailureOrigin
    """
    Where the exception was raised.
    """

    exception_message: str
    """
    The text of the exception.
    """

    failing_behaviour: str | None
    """
    The name of the innermost behaviour on the stack, normally the annotator that
    failed; None if no behaviour is on it.
    """

    traceback_with_variables: str
    """
    The formatted traceback, listing the variables of every frame below it.
    """

    @classmethod
    def from_exception(
        cls, *, exception: BaseException, maximum_variable_length: int = 2000
    ) -> FailureRecord:
        """
        Record ``exception`` while the frames of its stack are still alive.

        :param maximum_variable_length: How many characters of the text of one variable
            are kept.
        """
        stack = list(walk_tb(exception.__traceback__))
        behaviours = [
            frame.f_locals["self"]
            for frame, _ in stack
            if isinstance(frame.f_locals.get("self"), Behaviour)
        ]
        innermost_frame, innermost_line = stack[-1] if stack else (None, None)
        traceback_exception = TracebackException.from_exception(
            exception, capture_locals=True
        )
        cls.shorten_variables(
            traceback_exception=traceback_exception,
            maximum_variable_length=maximum_variable_length,
        )
        exception_type = type(exception)
        return cls(
            time_of_failure=datetime.now(),
            origin=FailureOrigin(
                exception_type=f"{exception_type.__module__}.{exception_type.__qualname__}",
                file_name=(
                    innermost_frame.f_code.co_filename
                    if innermost_frame is not None
                    else None
                ),
                line_number=innermost_line,
            ),
            exception_message=str(exception),
            failing_behaviour=behaviours[-1].name if behaviours else None,
            traceback_with_variables="".join(traceback_exception.format()),
        )

    @staticmethod
    def shorten_variables(
        *, traceback_exception: TracebackException, maximum_variable_length: int
    ) -> None:
        """
        Cut the text of every variable of ``traceback_exception`` and of every exception
        it was raised from or while handling to ``maximum_variable_length`` characters.
        """
        pending = [traceback_exception]
        while pending:
            current = pending.pop()
            for frame_summary in current.stack:
                frame_summary.locals = {
                    name: text[:maximum_variable_length]
                    for name, text in frame_summary.locals.items()
                }
            pending.extend(
                chained
                for chained in (current.__cause__, current.__context__)
                if chained is not None
            )

    def to_text(self) -> str:
        """
        :return: The record as a section of a plain text file.
        """
        return (
            f"=== {self.time_of_failure.isoformat()} "
            f"{self.origin.exception_type} in {self.failing_behaviour}\n"
            f"{self.origin.file_name}:{self.origin.line_number}\n"
            f"{self.exception_message}\n\n"
            f"{self.traceback_with_variables}\n"
        )
