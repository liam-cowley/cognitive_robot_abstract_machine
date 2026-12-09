"""
Sensor data storage to filesystem.

This module provides an annotator for:

* Storing sensor data to local filesystem
* Supporting color and depth images
* Saving camera calibration info
* Using consistent naming schemes

The module uses:

* OpenCV image writing
* JSON serialization
* Timestamp-based filenames
* Configurable storage paths

.. note::
   Designed to work with robokudo.io.file_reader_interface.
"""

from __future__ import annotations

# %% Imports
import logging
from pathlib import Path
from timeit import default_timer

from py_trees.common import Status

from robokudo.annotators.core import BaseAnnotator
from robokudo.io.frame_files import FrameFileWriter

logger = logging.getLogger(__name__)


class FileWriter(BaseAnnotator):
    """
    Sensor data storage to filesystem.

    This module provides methods to store sensor data into the local filesystem.
    This way you can work on recorded data without having to use bag files.
    It is intended to be used with robokudo.io.file_reader_interface

    .. note::
       Target directory must exist and be writable.
    """

    class Descriptor(BaseAnnotator.Descriptor):
        """
        Configuration descriptor for file writer.
        """

        class Parameters:
            """
            Parameters for configuring file storage.

            .. note::
               filename_prefix should match FileReader configuration.
            """

            def __init__(self) -> None:
                self.target_dir: str = "/tmp/"
                """
                Directory to store files in
                """

                self.filename_prefix: str = "rk_"
                """
                Prefix for generated filenames, make sure that this matches the FileReader filename_prefix
                """

        # Overwrite the parameters explicitly to enable auto-completion
        parameters = Parameters()

    def __init__(
        self,
        name: str = "FileWriter",
        descriptor: FileWriter.Descriptor | None = None,
    ) -> None:
        """
        Initialize the file writer.

        :param name: Name of this annotator instance
        :param descriptor: Configuration descriptor
        """
        super().__init__(name, descriptor)
        self.initialized = False

        logger.debug("%s.__init__()" % self.__class__.__name__)
        logger.debug(f"Writing files to {self.descriptor.parameters.target_dir}")
        self.target_dir_path: Path = Path(self.descriptor.parameters.target_dir)

        if self.target_dir_path.exists() and self.target_dir_path.is_dir():
            self.initialized = True
        else:
            logger.error(
                f"{self.descriptor.parameters.target_dir} is not existing or not a directory"
            )

    def update(self) -> Status:
        """
        Store the RGB-D frame of the CAS with :class:`~robokudo.io.frame_files.FrameFileWriter`.

        :return: SUCCESS after storing, FAILURE if not initialized
        """
        start_timer = default_timer()

        if not self.initialized:
            logger.error(
                "FileWriter has not been properly instantiated. Check error log for __init__ errors."
            )
            return Status.FAILURE

        FrameFileWriter(
            target_directory=self.target_dir_path,
            filename_prefix=self.descriptor.parameters.filename_prefix,
        ).write_frame(cas=self.get_cas())

        end_timer = default_timer()
        self.feedback_message = f"Processing took {(end_timer - start_timer):.4f}s"
        return Status.SUCCESS
