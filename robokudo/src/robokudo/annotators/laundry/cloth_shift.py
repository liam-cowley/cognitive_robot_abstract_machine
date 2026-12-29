"""
Annotates how far a cloth lies from where it was last seen as a whole, for a camera
that sees only a part of it, such as the one in a gripper about to grasp it.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import cv2
import numpy as np
from krrood.patterns.classproperty import classproperty
from krrood_image.color import Color
from krrood_spatial_math.spatial_types import Vector3Dimensional
from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.annotators.laundry.cloth_outline_matcher import (
    ClothOutlineMatcher,
    ProjectedPoints,
)
from robokudo.annotators.laundry.cloth_segmenter import (
    ClothSegmenter,
    SegmentAnythingClothSegmenter,
)
from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types.camera import CameraObservation
from robokudo.types.cloth_edges import ClothEdgeAnnotation
from robokudo.types.cloth_shift import ClothShiftAnnotation
from robokudo.types.obstruction import ObstructionAnnotation

if TYPE_CHECKING:
    import numpy.typing as npt

# %% configuration


@dataclass(kw_only=True)
class ClothShiftParameters(AnnotatorParameters):
    """
    Parameters of the ClothShiftAnnotator.
    """

    segmenter: ClothSegmenter = field(default_factory=SegmentAnythingClothSegmenter)
    """
    Tells which pixels show the cloth.
    """

    matcher: ClothOutlineMatcher = field(default_factory=ClothOutlineMatcher)
    """
    Finds the shift from the part of the outline in view.
    """

    greatest_mean_distance: float = 0.0035
    """
    Up to which mean distance between the outlines a shift is believed, in metres.
    """

    least_viewing_angle: float = float(np.radians(30.0))
    """
    How steeply the camera has to look onto the surface at least, in radians, as a flat
    view does not tell how far away the cloth ends.
    """

    example_distance: float = 0.03
    """
    How far from the expected outline pixels surely show the cloth or surely do not, in
    metres.
    """

    example_reach: float = 0.17
    """
    How far around the middle of the view examples are taken, in metres.
    """

    example_spacing: float = 0.015
    """
    The distance between neighbouring candidates for examples, in metres.
    """

    example_count: int = 5
    """
    How many examples of the cloth, and of what lies beside it, are used at most.
    """

    obstruction_distance: int = 6
    """
    How far from something that hides the cloth examples are kept, in pixels.
    """


@dataclass(kw_only=True)
class ClothShiftDescriptor(AnnotatorDescriptor[ClothShiftParameters]):
    """
    Declarative configuration of :class:`ClothShiftAnnotator`.
    """

    parameters: ClothShiftParameters = field(
        default_factory=ClothShiftParameters.from_defaults
    )
    """
    Effective settings initialized from application and annotator defaults.
    """


# %% annotator


@dataclass(kw_only=True, eq=False)
class ClothShiftAnnotator(BaseAnnotator[ClothShiftDescriptor]):
    """
    Annotates how far a cloth on a horizontal surface lies from where
    :meth:`expect_cloth` was told, and draws its shifted outline into the color image.

    Needs no depth image. Pixels an :class:`ObstructionAnnotation` marks are not taken
    for the cloth's end. A frame that tells no reliable shift gets no annotation.

    .. note::
       Lens distortion is ignored, and the cloth is taken not to have turned.
    """

    _expected_outline: npt.NDArray[np.float64] | None = field(
        init=False, default=None, repr=False
    )
    """
    The (x, y, z) of the points of the outline the cloth is expected to have.
    """

    _last_shift: npt.NDArray[np.float64] = field(
        init=False, default_factory=lambda: np.zeros(2), repr=False
    )
    """
    The (x, y) of the last shift believed.
    """

    @classproperty
    def outline_color(cls) -> Color:
        """
        The color the shifted outline is drawn in.
        """
        return Color.from_red_green_blue(red=1.0, green=0.0, blue=1.0)

    def expect_cloth(self, *, cloth: ClothEdgeAnnotation) -> None:
        """
        Compare the frames from now on with a cloth seen before.

        :param cloth: The cloth as a camera saw it as a whole, in the world.
        """
        self._expected_outline = cloth.outline
        self._last_shift = np.zeros(2)

    def update(self) -> Status:
        """
        Annotate the shift of the expected cloth, if one is expected and in view.
        """
        cas = self.get_cas()
        color_image = cas.color_image
        visualization_image = color_image.copy()
        self.get_annotator_output_struct().set_image(img=visualization_image)
        if self._expected_outline is None:
            return Status.SUCCESS
        observation = cas.require_camera_observation()
        is_hidden = np.zeros(color_image.shape[:2], dtype=bool)
        for obstruction in cas.filter_annotations_by_type(
            type_to_include=ObstructionAnnotation
        ):
            is_hidden |= obstruction.is_obstructed
        annotation = self.shift_annotation(
            color_image=color_image,
            is_hidden=is_hidden,
            camera_observation=observation,
        )
        if annotation is None:
            return Status.SUCCESS
        cas.annotations.append(annotation)
        self.draw_outline(image=visualization_image, camera_observation=observation)
        return Status.SUCCESS

    def shift_annotation(
        self,
        *,
        color_image: npt.NDArray[np.uint8],
        is_hidden: npt.NDArray[np.bool_],
        camera_observation: CameraObservation,
    ) -> ClothShiftAnnotation | None:
        """
        :param color_image: The color image in BGR channel order.
        :param is_hidden: Which pixels show something that may hide the cloth.
        :param camera_observation: The camera and where it was, with a pose.
        :return: The cloth's shift, or ``None`` if the frame does not tell it reliably.
        """
        parameters = self.descriptor.parameters
        middle = self.middle_of_view(camera_observation=camera_observation)
        if middle is None:
            return None
        examples = self.example_points(middle=middle)
        depths = self.depths_inside(points=examples)
        on_cloth, beside_cloth = (
            self.visible_examples(
                points=examples[is_example],
                is_hidden=is_hidden,
                camera_observation=camera_observation,
            )
            for is_example in (
                depths > parameters.example_distance,
                depths < -parameters.example_distance,
            )
        )
        if len(on_cloth) == 0:
            return None
        is_cloth = parameters.segmenter.cloth_pixels(
            color_image=color_image, on_cloth=on_cloth, beside_cloth=beside_cloth
        )
        match = parameters.matcher.match(
            outline=self._expected_outline,
            is_cloth=is_cloth & ~is_hidden,
            is_hidden=is_hidden,
            camera_observation=camera_observation,
            start=self._last_shift,
        )
        if match is None or match.mean_distance > parameters.greatest_mean_distance:
            return None
        self._last_shift = match.shift
        return ClothShiftAnnotation(
            source=self.get_class_name(),
            shift=Vector3Dimensional(
                *match.shift,
                0.0,
                reference_frame=camera_observation.world_T_camera_or_raise().reference_frame,
            ),
            mean_distance=match.mean_distance,
        )

    def middle_of_view(
        self, *, camera_observation: CameraObservation
    ) -> npt.NDArray[np.float64] | None:
        """
        :param camera_observation: The camera and where it was, with a pose.
        :return: The (x, y, z) of the point of the expected outline seen closest to the
            middle of the image, or ``None`` if the camera looks onto it too flatly.
        """
        world_T_camera = camera_observation.world_T_camera_or_raise().to_np()
        outline = self._expected_outline + np.append(self._last_shift, 0.0)
        projected = ProjectedPoints.from_world_points(
            points=outline, camera_observation=camera_observation, border=0
        )
        if not projected.is_in_image.any():
            return None
        principal_point = camera_observation.effective_camera_model.principal_point
        from_middle = np.linalg.norm(
            projected.pixels - (float(principal_point.x), float(principal_point.y)),
            axis=1,
        )
        middle = outline[np.where(projected.is_in_image, from_middle, np.inf).argmin()]
        to_camera = world_T_camera[:3, 3] - middle
        viewing_angle = np.arcsin(to_camera[2] / np.linalg.norm(to_camera))
        if viewing_angle < self.descriptor.parameters.least_viewing_angle:
            return None
        return middle

    def example_points(
        self, *, middle: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param middle: The (x, y, z) of the point to surround.
        :return: The (x, y, z) of points on the surface around it, one per row.
        """
        parameters = self.descriptor.parameters
        steps = np.arange(
            -parameters.example_reach,
            parameters.example_reach,
            parameters.example_spacing,
        )
        offsets = np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
        offsets = offsets[np.linalg.norm(offsets, axis=1) < parameters.example_reach]
        return middle + np.column_stack([offsets, np.zeros(len(offsets))])

    def depths_inside(
        self, *, points: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param points: The (x, y, z) of points on the surface, one per row.
        :return: How far inside the expected outline, moved by the last shift, each
            point lies, in metres, negative outside.
        """
        polygon = (
            (self._expected_outline[:, :2] + self._last_shift)
            .astype(np.float32)
            .reshape(-1, 1, 2)
        )
        return np.array(
            [
                cv2.pointPolygonTest(polygon, (float(x), float(y)), True)
                for x, y in points[:, :2]
            ]
        )

    def visible_examples(
        self,
        *,
        points: npt.NDArray[np.float64],
        is_hidden: npt.NDArray[np.bool_],
        camera_observation: CameraObservation,
    ) -> npt.NDArray[np.float64]:
        """
        :param points: The (x, y, z) of candidates in the world, one per row.
        :param is_hidden: Which pixels show something that may hide the cloth.
        :param camera_observation: The camera and where it was, with a pose.
        :return: The (x, y) of the pixels of a few candidates in view, far from each
            other, the first of them closest to the middle of the image.
        """
        parameters = self.descriptor.parameters
        distance = parameters.obstruction_distance
        projected = ProjectedPoints.from_world_points(
            points=points, camera_observation=camera_observation, border=distance
        )
        pixels = projected.pixels[projected.is_in_image]
        is_near_obstruction = cv2.dilate(
            is_hidden.astype(np.uint8),
            np.ones((2 * distance + 1, 2 * distance + 1), dtype=np.uint8),
        )
        columns, rows = pixels.astype(int).T
        pixels = pixels[is_near_obstruction[rows, columns] == 0]
        if len(pixels) == 0:
            return pixels
        principal_point = camera_observation.effective_camera_model.principal_point
        from_middle = np.linalg.norm(
            pixels - (float(principal_point.x), float(principal_point.y)), axis=1
        )
        chosen = [int(from_middle.argmin())]
        to_chosen = np.linalg.norm(pixels - pixels[chosen[0]], axis=1)
        while len(chosen) < min(parameters.example_count, len(pixels)):
            chosen.append(int(to_chosen.argmax()))
            to_chosen = np.minimum(
                to_chosen, np.linalg.norm(pixels - pixels[chosen[-1]], axis=1)
            )
        return pixels[chosen]

    def draw_outline(
        self,
        *,
        image: npt.NDArray[np.uint8],
        camera_observation: CameraObservation,
    ) -> None:
        """
        Draw the expected outline where the cloth was found.

        :param image: The color image in BGR channel order, drawn into.
        :param camera_observation: The camera and where it was, with a pose.
        """
        projected = ProjectedPoints.from_world_points(
            points=self._expected_outline + np.append(self._last_shift, 0.0),
            camera_observation=camera_observation,
            border=0,
        )
        red, green, blue = self.outline_color.to_red_green_blue()
        color = tuple(
            round(channel * np.iinfo(np.uint8).max) for channel in (blue, green, red)
        )
        for column, row in projected.pixels[projected.is_in_image].astype(int):
            cv2.circle(image, (int(column), int(row)), 1, color, -1)
