"""
Annotates how far a cloth lies from where it was last seen as a whole, for a camera
that sees only a part of it.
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
    OutlineMatch,
    ProjectedPoints,
)
from robokudo.annotators.laundry.cloth_segmenter import (
    ClothSegmenter,
    SegmentAnythingClothSegmenter,
)
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types.cloth_shift import ClothShiftAnnotation
from robokudo.types.obstruction import ObstructionAnnotation

if TYPE_CHECKING:
    import numpy.typing as npt

    from robokudo.types.camera import CameraObservation
    from robokudo.types.cloth_edges import ClothEdgeAnnotation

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
    Up to which mean distance between the outlines a shift is believed, in metres across
    the line of sight.
    """

    greatest_shift: float = 0.08
    """
    How far from where it is expected the cloth may lie, in metres.
    """

    least_viewing_angle: float = float(np.radians(30.0))
    """
    How steeply the camera has to look onto the surface at least, in radians.
    """

    example_margin: float = 0.01
    """
    How much farther from the expected outline than the matcher searches an example lies
    at least, in metres.
    """

    example_reach: float = 0.2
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

    obstruction_margin_in_pixels: int = 6
    """
    How far from something that hides the cloth examples are kept.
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


# %% the cloth seen before


@dataclass(kw_only=True)
class ExpectedCloth:
    """
    A cloth a camera saw as a whole, and how far it has moved since.
    """

    outline: npt.NDArray[np.float64]
    """
    The (x, y, z) of the points of its outline where it was seen, one per row.
    """

    is_end: npt.NDArray[np.bool_]
    """
    At which of the points the cloth ends, and not only the view of it.
    """

    shift: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(2))
    """
    The (x, y) of the last shift believed, in metres.
    """

    @classmethod
    def from_annotation(
        cls, *, cloth: ClothEdgeAnnotation, hidden_margin: float = 0.01
    ) -> ExpectedCloth:
        """
        :param cloth: The cloth as a camera saw it as a whole, in the world.
        :param hidden_margin: Up to which distance from where something hid the cloth it
            is not taken to end, in metres.
        :return: The cloth where it was seen.
        """
        hidden_outline = cloth.hidden_outline[np.newaxis, :, :2]
        to_hidden = np.linalg.norm(
            cloth.outline[:, np.newaxis, :2] - hidden_outline, axis=2
        ).min(axis=1, initial=np.inf)
        return cls(outline=cloth.outline, is_end=to_hidden > hidden_margin)

    @property
    def shifted_outline(self) -> npt.NDArray[np.float64]:
        """
        The (x, y, z) of the points of its outline where it was last found.
        """
        return self.outline + np.append(self.shift, 0.0)

    def depths_inside(
        self, *, points: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param points: The (x, y, z) of points on the surface, one per row.
        :return: How far inside the cloth, where it was last found, each point lies, in
            metres, negative outside and zero where the cloth may reach out of what was
            seen of it.
        """
        outline = self.shifted_outline[:, :2]
        polygon = outline.astype(np.float32).reshape(-1, 1, 2)
        depths = np.array(
            [
                cv2.pointPolygonTest(polygon, (float(x), float(y)), True)
                for x, y in points[:, :2]
            ]
        )
        nearest = np.linalg.norm(
            points[:, np.newaxis, :2] - outline[np.newaxis], axis=2
        ).argmin(axis=1)
        return np.where((depths < 0.0) & ~self.is_end[nearest], 0.0, depths)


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

    _expected_cloth: ExpectedCloth | None = field(init=False, default=None, repr=False)
    """
    The cloth the frames are compared with.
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
        self._expected_cloth = ExpectedCloth.from_annotation(cloth=cloth)

    def update(self) -> Status:
        """
        Annotate the shift of the expected cloth, if one is expected and in view.
        """
        cas = self.get_cas()
        color_image = cas.color_image
        visualization_image = color_image.copy()
        self.get_annotator_output_struct().set_image(img=visualization_image)
        cloth = self._expected_cloth
        if cloth is None:
            return Status.SUCCESS
        observation = cas.require_camera_observation()
        is_hidden = np.zeros(color_image.shape[:2], dtype=bool)
        for obstruction in cas.filter_annotations_by_type(
            type_to_include=ObstructionAnnotation
        ):
            is_hidden |= obstruction.is_obstructed
        match = self.match_cloth(
            cloth=cloth,
            color_image=color_image,
            is_hidden=is_hidden,
            camera_observation=observation,
        )
        if match is None:
            return Status.SUCCESS
        cloth.shift = match.shift
        cas.annotations.append(
            ClothShiftAnnotation(
                source=self.get_class_name(),
                shift=Vector3Dimensional(
                    *match.shift,
                    0.0,
                    reference_frame=observation.world_T_camera_or_raise().reference_frame,
                ),
                mean_distance=match.mean_distance,
            )
        )
        self.draw_outline(
            cloth=cloth, image=visualization_image, camera_observation=observation
        )
        return Status.SUCCESS

    def match_cloth(
        self,
        *,
        cloth: ExpectedCloth,
        color_image: npt.NDArray[np.uint8],
        is_hidden: npt.NDArray[np.bool_],
        camera_observation: CameraObservation,
    ) -> OutlineMatch | None:
        """
        :param cloth: The cloth to find.
        :param color_image: The color image in BGR channel order.
        :param is_hidden: Which pixels show something that may hide the cloth.
        :param camera_observation: The camera and where it was, with a pose.
        :return: How the cloth's outline has to be shifted, or ``None`` if the frame does
            not tell it reliably.
        """
        parameters = self.descriptor.parameters
        middle = self.outline_point_nearest_image_middle(
            cloth=cloth, camera_observation=camera_observation
        )
        if (
            middle is None
            or self.viewing_angle(point=middle, camera_observation=camera_observation)
            < parameters.least_viewing_angle
        ):
            return None
        examples = self.example_points(middle=middle)
        depths = cloth.depths_inside(points=examples)
        example_distance = parameters.matcher.farthest_shift + parameters.example_margin
        on_cloth, beside_cloth = (
            self.visible_examples(
                points=examples[is_example],
                is_hidden=is_hidden,
                camera_observation=camera_observation,
            )
            for is_example in (depths > example_distance, depths < -example_distance)
        )
        if len(on_cloth) == 0:
            return None
        is_cloth = parameters.segmenter.cloth_pixels(
            color_image=color_image, on_cloth=on_cloth, beside_cloth=beside_cloth
        )
        match = parameters.matcher.match(
            outline=cloth.outline[cloth.is_end],
            is_cloth=is_cloth & ~is_hidden,
            is_hidden=is_hidden,
            camera_observation=camera_observation,
            start=cloth.shift,
        )
        if (
            match is None
            or match.mean_distance > parameters.greatest_mean_distance
            or np.linalg.norm(match.shift) > parameters.greatest_shift
        ):
            return None
        return match

    @staticmethod
    def outline_point_nearest_image_middle(
        *, cloth: ExpectedCloth, camera_observation: CameraObservation
    ) -> npt.NDArray[np.float64] | None:
        """
        :param cloth: The cloth where it was last found.
        :param camera_observation: The camera and where it was, with a pose.
        :return: The (x, y, z) of the point of the outline seen closest to the middle of
            the image, or ``None`` if none is in the image.
        """
        outline = cloth.shifted_outline
        projected = ProjectedPoints.from_world_points(
            points=outline, camera_observation=camera_observation, border=0
        )
        if not projected.is_in_image.any():
            return None
        return outline[
            np.where(
                projected.is_in_image, projected.pixels_from_middle, np.inf
            ).argmin()
        ]

    @staticmethod
    def viewing_angle(
        *, point: npt.NDArray[np.float64], camera_observation: CameraObservation
    ) -> float:
        """
        :param point: The (x, y, z) of a point on the surface.
        :param camera_observation: The camera and where it was, with a pose.
        :return: How steeply the camera looks onto the surface there, in radians.
        """
        world_T_camera = camera_observation.world_T_camera_or_raise().to_np()
        point_to_camera = world_T_camera[:3, 3] - point
        return float(np.arcsin(point_to_camera[2] / np.linalg.norm(point_to_camera)))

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
        margin = parameters.obstruction_margin_in_pixels
        projected = ProjectedPoints.from_world_points(
            points=points, camera_observation=camera_observation, border=margin
        )
        pixels = projected.pixels[projected.is_in_image]
        is_near_obstruction = cv2.dilate(
            is_hidden.astype(np.uint8),
            np.ones((2 * margin + 1, 2 * margin + 1), dtype=np.uint8),
        )
        columns, rows = pixels.astype(int).T
        is_visible = is_near_obstruction[rows, columns] == 0
        pixels = pixels[is_visible]
        if len(pixels) == 0:
            return pixels
        from_middle = projected.pixels_from_middle[projected.is_in_image][is_visible]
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
        cloth: ExpectedCloth,
        image: npt.NDArray[np.uint8],
        camera_observation: CameraObservation,
    ) -> None:
        """
        Draw the outline of a cloth where it was last found.

        :param cloth: The cloth.
        :param image: The color image in BGR channel order, drawn into.
        :param camera_observation: The camera and where it was, with a pose.
        """
        projected = ProjectedPoints.from_world_points(
            points=cloth.shifted_outline,
            camera_observation=camera_observation,
            border=0,
        )
        red, green, blue = self.outline_color.to_red_green_blue()
        color = tuple(
            round(channel * np.iinfo(np.uint8).max) for channel in (blue, green, red)
        )
        for column, row in projected.pixels[projected.is_in_image].astype(int):
            cv2.circle(image, (int(column), int(row)), 1, color, -1)
