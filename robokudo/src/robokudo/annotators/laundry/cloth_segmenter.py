"""
Ways to tell which pixels show a cloth, given a few pixels that do and a few that do
not.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from typing_extensions import TYPE_CHECKING
from ultralytics import SAM as SegmentAnythingModel

if TYPE_CHECKING:
    import numpy.typing as npt

# %% examples


class ExampleLabel(IntEnum):
    """
    How a Segment Anything model is told what an example pixel shows.
    """

    BESIDE_OBJECT = 0
    """
    Something else than the object to segment.
    """

    ON_OBJECT = 1
    """
    The object to segment.
    """


# %% segmenters


@dataclass(kw_only=True, eq=False)
class ClothSegmenter(ABC):
    """
    Tells which pixels show the cloth that some example pixels lie on.
    """

    @abstractmethod
    def cloth_pixels(
        self,
        *,
        color_image: npt.NDArray[np.uint8],
        on_cloth: npt.NDArray[np.float64],
        beside_cloth: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.bool_]:
        """
        :param color_image: The color image in BGR channel order.
        :param on_cloth: The (x, y) of pixels showing the cloth, at least one, one per
            row.
        :param beside_cloth: The (x, y) of pixels showing something else, one per row.
        :return: Which pixels show the cloth, by row and column.
        """


@dataclass(kw_only=True, eq=False)
class SegmentAnythingClothSegmenter(ClothSegmenter):
    """
    Segments cloth of any color and pattern with a Segment Anything model.
    """

    model_file: Path = field(default_factory=lambda: Path("mobile_sam.pt"))
    """
    The model's weights, downloaded by ultralytics if it knows the name.
    """

    device: torch.device = field(
        default_factory=lambda: torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    )
    """
    What the model runs on.
    """

    @cached_property
    def _model(self) -> SegmentAnythingModel:
        """
        The model read from :attr:`model_file` when it is first needed.
        """
        return SegmentAnythingModel(str(self.model_file))

    def cloth_pixels(
        self,
        *,
        color_image: npt.NDArray[np.uint8],
        on_cloth: npt.NDArray[np.float64],
        beside_cloth: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.bool_]:
        [result] = self._model.predict(
            color_image,
            points=[np.concatenate([on_cloth, beside_cloth]).tolist()],
            labels=[
                [ExampleLabel.ON_OBJECT] * len(on_cloth)
                + [ExampleLabel.BESIDE_OBJECT] * len(beside_cloth)
            ],
            device=self.device,
            verbose=False,
        )
        if result.masks is None or len(result.masks.data) == 0:
            return np.zeros(color_image.shape[:2], dtype=bool)
        return result.masks.data[0].cpu().numpy().astype(bool)
