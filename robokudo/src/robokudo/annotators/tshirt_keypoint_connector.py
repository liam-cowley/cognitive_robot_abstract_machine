"""
Records the keypoints found on detected T-shirts as their grasp points in the semantic
digital twin.
"""

from __future__ import annotations

from py_trees.common import Status

from robokudo import world
from robokudo.annotators.core import BaseAnnotator
from robokudo.annotators.exceptions import TShirtNotAnnotated
from robokudo.cas import CAS
from robokudo.types.scene import ObjectHypothesis
from robokudo.types.tshirt_keypoints import TShirtKeypointAnnotation
from semantic_digital_twin.semantic_annotations.semantic_annotations import TShirt

# %% annotator


class TShirtKeypointConnector(BaseAnnotator):
    """
    Records the latest keypoints found on each believed T-shirt as the grasp points of
    the :class:`TShirt` annotating its body.
    """

    def __init__(
        self,
        name: str = "TShirtKeypointConnector",
        descriptor: BaseAnnotator.Descriptor | None = None,
    ) -> None:
        super().__init__(name, descriptor)

    def update(self) -> Status:
        """
        Record the keypoints found on each T-shirt on its body's T-shirt annotation.

        :raises TShirtNotAnnotated: If a T-shirt with keypoints has a body that is not
            annotated as a T-shirt.
        """
        perception_world = world.world_instance()
        for hypothesis in self.get_cas().filter_annotations_by_type(ObjectHypothesis):
            keypoint_annotations = CAS.filter_by_type(
                TShirtKeypointAnnotation, hypothesis.annotations
            )
            body = world.find_believed_body(hypothesis)
            if len(keypoint_annotations) == 0 or body is None:
                continue
            t_shirt = world.find_semantic_annotation(body, TShirt)
            if t_shirt is None:
                raise TShirtNotAnnotated(body=body)
            with perception_world.modify_world():
                t_shirt.update_keypoint_grasp_points(
                    keypoint_grasp_points=[
                        detected.position
                        for detected in keypoint_annotations[-1].keypoints
                    ]
                )
        return Status.SUCCESS
