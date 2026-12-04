"""
Exceptions raised by RoboKudo annotators.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
from typing_extensions import TYPE_CHECKING

from robokudo.exceptions import RoboKudoError

if TYPE_CHECKING:
    from semantic_digital_twin.world_description.world_entity import Body


# %% Collection reader placement
@dataclass
class InvalidCollectionReaderParent(RoboKudoError):
    """
    A collection reader has no parent sequence to initialize.
    """

    def error_message(self) -> str:
        """
        Identify the invalid reader placement.
        """
        return "The collection reader's parent is not a behavior-tree sequence."

    def suggest_correction(self) -> str:
        """
        Describe valid placement of the reader.
        """
        return "Add the collection reader to a pipeline or sequence before ticking it."


# %% Analysis contracts
@dataclass
class InvalidAnalysisData(RoboKudoError):
    """
    Analysis data does not satisfy its required type.
    """

    expected_type: type
    """
    Type required by the analysis operation.
    """
    actual_type: type
    """
    Type of the supplied data.
    """

    def error_message(self) -> str:
        return f"Expected {self.expected_type.__name__}, received {self.actual_type.__name__}."

    def suggest_correction(self) -> str:
        return "Provide analysis data of the required type."


@dataclass
class EmptyAnalysisScope(RoboKudoError, ValueError):
    """
    An analysis scope selects no data.
    """

    analysis_scope: object
    """
    Scope that selected no analysis data.
    """

    def error_message(self) -> str:
        return f"Analysis scope selected no data: {self.analysis_scope!r}."

    def suggest_correction(self) -> str:
        return "Select an available CAS view or annotation type."


# %% model configuration


@dataclass
class NotAPoseModelException(RoboKudoError, ValueError):
    """
    Raised when an annotator that reads body keypoints loaded a model reporting none.
    """

    annotator_name: str
    """
    Name of the annotator whose model reports no keypoints.
    """

    model: str
    """
    The model the annotator loaded.
    """

    def error_message(self) -> str:
        return f"{self.annotator_name} loaded {self.model}, which reports no body keypoints."

    def suggest_correction(self) -> str:
        return "set 'pretrained_model' to a YOLO pose model, e.g. 'yolov8n-pose.pt'."


# %% object pose estimation


@dataclass
class DuplicateObjectClassMesh(RoboKudoError, ValueError):
    """
    Raised when more than one mesh is configured for an object class.
    """

    class_name: str
    """
    The object class with more than one mesh.
    """

    def error_message(self) -> str:
        return f"More than one mesh is configured for the class '{self.class_name}'."

    def suggest_correction(self) -> str:
        return "Configure exactly one mesh per class name."


@dataclass
class ImageResolutionMismatch(RoboKudoError, ValueError):
    """
    Raised when the color and the depth image of a frame differ in resolution.
    """

    color_image_resolution: CameraResolution
    """
    Resolution of the color image.
    """

    depth_image_resolution: CameraResolution
    """
    Resolution of the depth image.
    """

    def error_message(self) -> str:
        return (
            f"The color image has the resolution {self.color_image_resolution}, the "
            f"depth image {self.depth_image_resolution}."
        )

    def suggest_correction(self) -> str:
        return "Scale the color image to the resolution of the depth image."


# %% Cloth unfolding
@dataclass
class ClothMaskMissing(RoboKudoError, ValueError):
    """
    A detected cloth has no mask to outline it by.
    """

    annotator_name: str
    """
    Name of the annotator that detected the cloth.
    """

    def error_message(self) -> str:
        return f"{self.annotator_name} detected a cloth without segmenting it."

    def suggest_correction(self) -> str:
        return f"enable 'precision_mode' of {self.annotator_name}."


@dataclass
class TShirtNotUnique(RoboKudoError, LookupError):
    """
    The world does not hold exactly one T-shirt for perception to report about.
    """

    t_shirt_count: int
    """
    How many T-shirts the world holds.
    """

    def error_message(self) -> str:
        return (
            f"The world holds {self.t_shirt_count} T-shirts, so it is unclear which "
            f"one perception sees."
        )

    def suggest_correction(self) -> str:
        return "add exactly one T-shirt to the world before running the pipeline."


# %% laundry pickup
@dataclass
class CameraImageAxisVertical(RoboKudoError, ValueError):
    """
    The camera's image is turned so that its horizontal axis points straight up or down,
    which leaves no horizontal direction for a gripper to close along.
    """

    def error_message(self) -> str:
        return "The image's horizontal axis points straight up or down in the world."

    def suggest_correction(self) -> str:
        return "turn the camera so that its image is not rolled by a quarter turn."


@dataclass
class LaundryBasketNotAnnotated(RoboKudoError, LookupError):
    """
    A grasp on laundry was found in a basket whose body in the world is not annotated as
    a :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.LaundryBasket`.
    """

    body: Body
    """
    The body the world connector made of the basket.
    """

    def error_message(self) -> str:
        return f"The body {self.body.name} has no laundry basket annotation to record the grasp on."

    def suggest_correction(self) -> str:
        return (
            "map the laundry basket class to LaundryBasket in a SemanticAnnotationConnector "
            "that runs before the grasp is recorded."
        )


@dataclass
class FloorPlaneMissing(RoboKudoError, LookupError):
    """
    Laundry heights are measured from the floor, but no plane was detected in the CAS.
    """

    def error_message(self) -> str:
        return "No floor plane was detected to measure the laundry's height from."

    def suggest_correction(self) -> str:
        return "run a PlaneAnnotator before the LaundryGraspPoseAnnotator."


@dataclass(kw_only=True)
class GripperOpeningMissing(RoboKudoError, ValueError):
    """
    The laundry grasp keeps the gripper's fingers clear of the basket's walls, but no
    maximum opening of the gripper was configured.
    """

    def error_message(self) -> str:
        return "The LaundryGraspPoseAnnotator has no gripper_maximum_opening."

    def suggest_correction(self) -> str:
        return (
            "set its descriptor's gripper_maximum_opening from the robot in use, for "
            "example HSRBGripper.maximum_opening_width."
        )


# %% robot voice


@dataclass(kw_only=True)
class RobotVoiceMessagesUnavailable(RoboKudoError, ImportError):
    """
    Raised when the message package of the robot's speech engine cannot be found.
    """

    message_type: str
    """
    The message type the robot's speech engine reads its sentences in.
    """

    def error_message(self) -> str:
        return f"Speaking through the robot's voice needs the message type {self.message_type}."

    def suggest_correction(self) -> str:
        return "source the robot's ROS workspace, e.g. ~/hsr_core/install/setup.bash."


# %% T-shirt keypoints


@dataclass
class SurfacePlaneMissing(RoboKudoError, LookupError):
    """
    T-shirt keypoints are placed on the surface the shirt lies on, but no plane was
    detected in the CAS.
    """

    def error_message(self) -> str:
        return "No plane was detected to place the T-shirt's keypoints on."

    def suggest_correction(self) -> str:
        return "run a PlaneAnnotator before the TShirtKeypointAnnotator."


@dataclass
class TShirtNotAnnotated(RoboKudoError, LookupError):
    """
    Keypoints were found on a T-shirt whose body in the world is not annotated as a
    :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.TShirt`.
    """

    body: Body
    """
    The body the world connector made of the T-shirt.
    """

    def error_message(self) -> str:
        return f"The body {self.body.name} has no T-shirt annotation to record the keypoints on."

    def suggest_correction(self) -> str:
        return (
            "map the T-shirt class to TShirt in a SemanticAnnotationConnector that runs "
            "before the keypoints are recorded."
        )
