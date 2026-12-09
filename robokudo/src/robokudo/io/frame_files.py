"""
Camera frames stored as files that :class:`~robokudo.io.file_reader_interface.RGBDFileReaderInterface`
plays back.
"""

from __future__ import annotations

# %% Imports
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import cv2

from krrood.adapters.json_serializer import to_json
from robokudo.cas import CAS, CASViews

# %% File names


class FrameFileExtension(StrEnum):
    """
    The extension of the file each part of a frame is stored in.
    """

    JPEG = "jpg"
    """
    The color image.
    """

    PNG = "png"
    """
    The depth image, stored lossless.
    """

    JSON = "json"
    """
    The camera observation.
    """


# %% Writing


@dataclass(kw_only=True)
class FrameFileWriter:
    """
    Writes the RGB-D frame of a CAS into a directory, one file per view, named
    ``<prefix><CAS timestamp>_<view>.<extension>``.
    """

    target_directory: Path
    """
    The existing directory the files are written into.
    """

    filename_prefix: str = "rk_"
    """
    The prefix of every file name; the reader has to be configured with the same one.
    """

    def write_frame(self, *, cas: CAS) -> None:
        """
        Write the color image, the depth image and the camera observation of ``cas``.

        :raises CameraObservationMissing: If ``cas`` holds no camera observation.
        """
        observation = cas.require_camera_observation()
        cv2.imwrite(
            str(
                self.frame_file_path(
                    cas=cas,
                    view=CASViews.COLOR_IMAGE,
                    extension=FrameFileExtension.JPEG,
                )
            ),
            cas.color_image,
        )
        cv2.imwrite(
            str(
                self.frame_file_path(
                    cas=cas,
                    view=CASViews.DEPTH_IMAGE,
                    extension=FrameFileExtension.PNG,
                )
            ),
            cas.depth_image,
        )
        self.frame_file_path(
            cas=cas,
            view=CASViews.CAMERA_OBSERVATION,
            extension=FrameFileExtension.JSON,
        ).write_text(
            json.dumps(
                {
                    "camera_frame": observation.camera.root.name.name,
                    "effective_camera_model": to_json(
                        observation.effective_camera_model
                    ),
                    "timestamp_nanoseconds": observation.timestamp_nanoseconds,
                }
            )
        )

    def frame_file_path(
        self, *, cas: CAS, view: CASViews, extension: FrameFileExtension
    ) -> Path:
        """
        :return: The file ``view`` of the frame in ``cas`` is stored in.
        """
        return self.target_directory / (
            f"{self.filename_prefix}{cas.timestamp}_{view}.{extension}"
        )
