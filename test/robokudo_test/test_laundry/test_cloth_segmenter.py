"""
Tests for telling the pixels of a cloth with a Segment Anything model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import torch
from robokudo.annotators.laundry import cloth_segmenter
from robokudo.annotators.laundry.cloth_segmenter import SegmentAnythingClothSegmenter
from robokudo.annotators.laundry.cloth_shift import ClothShiftAnnotator
from typing_extensions import Any

# %% a model without weights


@dataclass(kw_only=True)
class FoundMasks:
    """
    The masks of the objects a model is sure enough of.
    """

    data: torch.Tensor
    """
    One mask per object, by row and column.
    """


@dataclass(kw_only=True)
class ImageResult:
    """
    What a model tells about one image.
    """

    masks: FoundMasks | None
    """
    The masks, or ``None`` if the model proposed no object.
    """


@dataclass(kw_only=True)
class RecordedModel:
    """
    Answers every image alike, and records how it was loaded and asked.
    """

    masks: FoundMasks | None = None
    """
    The answer to every image.
    """

    files_loaded: list[str] = field(default_factory=list)
    """
    The files of weights read so far.
    """

    prompts: list[dict[str, Any]] = field(default_factory=list)
    """
    The points and labels given with each image.
    """

    def load(self, model_file: str) -> RecordedModel:
        """
        :param model_file: The file of weights to read.
        :return: The model.
        """
        self.files_loaded.append(model_file)
        return self

    def predict(
        self, color_image: np.ndarray, *, points: list, labels: list, **_: Any
    ) -> list[ImageResult]:
        """
        :param color_image: The image to segment.
        :param points: The pixels given as examples, per object.
        :param labels: Whether each of them lies on the object.
        :return: The result for the image.
        """
        self.prompts.append({"points": points, "labels": labels})
        return [ImageResult(masks=self.masks)]


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> RecordedModel:
    """
    :return: The model that is loaded instead of a Segment Anything model.
    """
    model = RecordedModel()
    monkeypatch.setattr(cloth_segmenter, "SegmentAnythingModel", model.load)
    return model


def cloth_pixels_told_by(*, segmenter: SegmentAnythingClothSegmenter) -> np.ndarray:
    """
    :param segmenter: The segmenter to ask about an image of three by four pixels.
    :return: The pixels it takes for the cloth.
    """
    return segmenter.cloth_pixels(
        color_image=np.zeros((3, 4, 3), dtype=np.uint8),
        on_cloth=np.array([[1.0, 2.0], [2.0, 2.0]]),
        beside_cloth=np.array([[3.0, 0.0]]),
    )


# %% loading


def test_creating_the_annotator_reads_no_model(model: RecordedModel) -> None:
    """
    An annotator given another segmenter does not read or download any weights.
    """
    ClothShiftAnnotator()

    assert model.files_loaded == []


def test_the_model_is_read_once(model: RecordedModel) -> None:
    """
    The weights are read for the first image and kept for the next.
    """
    segmenter = SegmentAnythingClothSegmenter(model_file=Path("weights.pt"))

    cloth_pixels_told_by(segmenter=segmenter)
    cloth_pixels_told_by(segmenter=segmenter)

    assert model.files_loaded == ["weights.pt"]


# %% asking the model


def test_the_examples_describe_a_single_object(model: RecordedModel) -> None:
    """
    All examples are given for the same object, those beside the cloth as not on it.
    """
    cloth_pixels_told_by(segmenter=SegmentAnythingClothSegmenter())

    [prompt] = model.prompts
    assert prompt["points"] == [[[1.0, 2.0], [2.0, 2.0], [3.0, 0.0]]]
    assert prompt["labels"] == [[1, 1, 0]]


def test_the_first_mask_shows_the_cloth(model: RecordedModel) -> None:
    """
    The mask is given by row and column, as booleans.
    """
    mask = torch.zeros((1, 3, 4))
    mask[0, 2, 1:3] = 1.0
    model.masks = FoundMasks(data=mask)

    is_cloth = cloth_pixels_told_by(segmenter=SegmentAnythingClothSegmenter())

    assert is_cloth.dtype == bool
    assert np.argwhere(is_cloth).tolist() == [[2, 1], [2, 2]]


@pytest.mark.parametrize("masks", [None, FoundMasks(data=torch.zeros((0, 3, 4)))])
def test_a_model_unsure_of_every_object_tells_no_cloth(
    model: RecordedModel, masks: FoundMasks | None
) -> None:
    """
    No pixel shows the cloth, whether no mask was proposed or none is sure enough.
    """
    model.masks = masks

    is_cloth = cloth_pixels_told_by(segmenter=SegmentAnythingClothSegmenter())

    assert is_cloth.shape == (3, 4)
    assert not is_cloth.any()
