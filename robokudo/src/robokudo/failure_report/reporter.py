"""
The failure reporter of a running analysis engine.
"""

from __future__ import annotations

# %% Imports
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from robokudo.defs import LOGGING_IDENTIFIER_MAIN_EXECUTABLE
from robokudo.failure_report.failure_record import FailureOrigin, FailureRecord
from robokudo.failure_report.recent_history import RecentFrames, RecentLogLines
from robokudo.failure_report.report import FailureReport
from robokudo.failure_report.run_environment import RunEnvironment
from robokudo.pipeline import Pipeline

# %% Reporter


@dataclass(kw_only=True, eq=False)
class FailureReporter:
    """
    Keeps what a running analysis engine recently saw, logged and failed with, and
    writes a failure report the first time each failure happens.

    It keeps the log lines of every logger from its creation until :meth:`close`.
    """

    analysis_engine_name: str
    """
    The name of the running analysis engine.
    """

    tree: Pipeline
    """
    The pipeline at the root of the behaviour tree of the analysis engine.
    """

    report_directory: Path = field(
        default_factory=lambda: Path.home() / "robokudo_failure_reports"
    )
    """
    The directory reports are written into; created when the first one is.
    """

    failure_capacity: int = 20
    """
    How many recent failures are kept and written into a report.
    """

    recent_frames: RecentFrames = field(default_factory=RecentFrames)
    """
    The recent camera frames of the pipelines of :attr:`tree`.
    """

    recent_log_lines: RecentLogLines = field(default_factory=RecentLogLines)
    """
    The recent log lines of every logger.
    """

    recent_failures: deque[FailureRecord] = field(init=False, repr=False)
    """
    The recent failures, oldest first.
    """

    newest_exception: BaseException | None = field(init=False, default=None, repr=False)
    """
    The exception of the newest failure, which keeps the variables of its stack alive
    until a newer one replaces it; None until something fails.
    """

    reported_origins: set[FailureOrigin] = field(init=False, default_factory=set)
    """
    The origins of the failures a report was written for.
    """

    def __post_init__(self) -> None:
        """
        Start without failures and keep the log lines of every logger from now on.
        """
        self.recent_failures = deque(maxlen=self.failure_capacity)
        logging.getLogger().addHandler(self.recent_log_lines)

    def remember_frames(self) -> None:
        """
        Keep the current camera frame of every pipeline of :attr:`tree`.
        """
        for behaviour in self.tree.iterate():
            if isinstance(behaviour, Pipeline):
                self.recent_frames.remember_frame(cas=behaviour.cas)

    def record_failure(self, *, exception: BaseException) -> Path | None:
        """
        Keep ``exception``, with the current camera frames, and write a report if no
        failure from the same origin was reported before.

        :return: The archive of the written report; None if none was written.
        """
        self.remember_frames()
        failure = FailureRecord.from_exception(exception=exception)
        self.recent_failures.append(failure)
        self.newest_exception = exception
        if failure.origin in self.reported_origins:
            return None
        self.reported_origins.add(failure.origin)
        return self.write_report()

    def write_report(self) -> Path:
        """
        Write what is kept as a new report into :attr:`report_directory`.

        :return: The archive of the report.
        """
        self.report_directory.mkdir(parents=True, exist_ok=True)
        archive_path = self.report_directory / (
            f"robokudo_failure_report_{datetime.now():%Y-%m-%dT%H-%M-%S-%f}.zip"
        )
        FailureReport(
            environment=RunEnvironment.from_analysis_engine(
                analysis_engine_name=self.analysis_engine_name, tree=self.tree
            ),
            failures=list(self.recent_failures),
            log_lines=list(self.recent_log_lines.lines),
            frames=list(self.recent_frames.frames),
            newest_exception=self.newest_exception,
        ).write_archive(archive_path=archive_path)
        logging.getLogger(LOGGING_IDENTIFIER_MAIN_EXECUTABLE).warning(
            f"Wrote a failure report to {archive_path}"
        )
        return archive_path

    def close(self) -> None:
        """
        Stop keeping log lines.
        """
        logging.getLogger().removeHandler(self.recent_log_lines)
