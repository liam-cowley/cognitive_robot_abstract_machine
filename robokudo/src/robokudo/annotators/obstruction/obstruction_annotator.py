"""
Annotates what stands between the camera and the surface it looks at.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import cv2
import numpy as np
from py_trees.common import Status

from robokudo.annotators.core import BaseAnnotator
from robokudo.annotators.obstruction.obstruction_finder import (
    ObstructionFinder,
    RobotFinder,
)
from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types.obstruction import ObstructionAnnotation

# %% configuration


@dataclass(kw_only=True)
class ObstructionParameters(AnnotatorParameters):
    """
    Parameters of the ObstructionAnnotator.
    """

    finder: ObstructionFinder = field(default_factory=RobotFinder)
    """
    Tells what stands in the way.
    """


@dataclass(kw_only=True)
class ObstructionDescriptor(AnnotatorDescriptor[ObstructionParameters]):
    """
    Declarative configuration of :class:`ObstructionAnnotator`.
    """

    parameters: ObstructionParameters = field(
        default_factory=ObstructionParameters.from_defaults
    )
    """
    Effective settings initialized from application and annotator defaults.
    """


# %% annotator


@dataclass(kw_only=True, eq=False)
class ObstructionAnnotator(BaseAnnotator[ObstructionDescriptor]):
    """
    Annotates which pixels show something in front of what perception looks at, and draws
    its outline into the color image.
    """

    def update(self) -> Status:
        """
        Annotate what stands in the way.
        """
        cas = self.get_cas()
        is_obstructed = self.descriptor.parameters.finder.obstructed_pixels(
            cas=cas, world=self.world
        )
        cas.annotations.append(
            ObstructionAnnotation(
                source=self.get_class_name(), is_obstructed=is_obstructed
            )
        )
        visualization_image = cas.get_copy(view_name=CASViews.COLOR_IMAGE)
        outlines, _ = cv2.findContours(
            is_obstructed.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(visualization_image, outlines, -1, (0, 165, 255), 2)
        self.get_annotator_output_struct().set_image(img=visualization_image)
        return Status.SUCCESS
