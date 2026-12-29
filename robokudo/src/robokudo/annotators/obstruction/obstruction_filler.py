"""
Replaces what stands in the way in the camera images by what it hides.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import cv2
import numpy as np
from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.annotators.obstruction.background_source import BackgroundSource
from robokudo.annotators.obstruction.surface_memory import RememberedSurface
from robokudo.annotators.obstruction.world_background import WorldBackground
from robokudo.cas import CAS, CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.exceptions import PlaneModelMissing
from robokudo.types.annotation import Plane
from robokudo.types.camera import RegisteredDepthImage
from robokudo.types.obstruction import ObstructionAnnotation

if TYPE_CHECKING:
    import numpy.typing as npt

# %% configuration


@dataclass(kw_only=True)
class ObstructionFillerParameters(AnnotatorParameters):
    """
    Parameters of the ObstructionFiller.
    """

    background_sources: list[BackgroundSource] = field(
        default_factory=lambda: [RememberedSurface(), WorldBackground()]
    )
    """
    Where to get what is hidden from: each shows only what those before it cannot.
    """


@dataclass(kw_only=True)
class ObstructionFillerDescriptor(AnnotatorDescriptor[ObstructionFillerParameters]):
    """
    Declarative configuration of :class:`ObstructionFiller`.
    """

    parameters: ObstructionFillerParameters = field(
        default_factory=ObstructionFillerParameters.from_defaults
    )
    """
    Effective settings initialized from application and annotator defaults.
    """


# %% annotator


@dataclass(kw_only=True, eq=False)
class ObstructionFiller(BaseAnnotator[ObstructionFillerDescriptor]):
    """
    Replaces every annotated obstruction in the color and the depth image, so that the
    annotators after this one see the surface behind it.

    .. note::
       Pixels no source can show stay as they are.
    """

    def update(self) -> Status:
        """
        Replace the obstructions in the images of the CAS.

        :raises PlaneModelMissing: If no plane was detected in the CAS.
        """
        cas = self.get_cas()
        planes = CAS.filter_by_type(type_to_include=Plane, input_list=cas.annotations)
        if len(planes) == 0:
            raise PlaneModelMissing(context="filling in obstructions")
        is_obstructed = np.zeros(cas.color_image.shape[:2], dtype=bool)
        for obstruction in cas.filter_annotations_by_type(
            type_to_include=ObstructionAnnotation
        ):
            is_obstructed |= obstruction.is_obstructed
        color = cas.get_copy(view_name=CASViews.COLOR_IMAGE)
        depth = np.zeros(is_obstructed.shape, dtype=np.float32)
        is_missing = is_obstructed.copy()
        for source in self.descriptor.parameters.background_sources:
            background = source.background(
                cas=cas,
                plane=planes[-1],
                is_obstructed=is_obstructed,
                world=self.world,
            )
            is_shown = (is_missing & background.is_known).astype(np.uint8)
            cv2.copyTo(background.color, is_shown, color)
            cv2.copyTo(background.depth, is_shown, depth)
            is_missing &= ~background.is_known
            if not is_missing.any():
                break
        depth_image = self.replaced_depth_image(
            depth=depth, is_replaced=is_obstructed & ~is_missing
        )
        cas.set(view_name=CASViews.COLOR_IMAGE, value=color)
        cas.set(view_name=CASViews.DEPTH_IMAGE, value=depth_image)
        self.get_annotator_output_struct().set_image(img=color)
        return Status.SUCCESS

    def replaced_depth_image(
        self, *, depth: npt.NDArray[np.float32], is_replaced: npt.NDArray[np.bool_]
    ) -> npt.NDArray:
        """
        :param depth: How far away color image pixels lie along the optical axis, in
            metres.
        :param is_replaced: Which color image pixels are to lie there.
        :return: The depth image of the CAS with those pixels replaced.
        """
        depth_image = self.get_cas().get_copy(view_name=CASViews.DEPTH_IMAGE)
        size = depth_image.shape[1::-1]
        millimetres = cv2.resize(
            depth * np.float32(RegisteredDepthImage.millimetres_per_metre),
            size,
            interpolation=cv2.INTER_NEAREST,
        )
        return cv2.copyTo(
            millimetres.astype(depth_image.dtype),
            cv2.resize(
                is_replaced.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
            ),
            depth_image,
        )
