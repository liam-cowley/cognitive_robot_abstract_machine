"""
Leads the hand to the T-shirt with the camera in its palm: from the approach until the
fingers close, every picture tells how far the cloth lies from where the head camera saw
it, and Giskard's goals move by that much.
"""

import os
import time
from pathlib import Path

import numpy as np
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional as T,
)
from krrood_spatial_math.spatial_types_2_dimensional import Point2Dimensional
from py_trees.blackboard import Blackboard
from robokudo.annotators.laundry.cloth_segmenter import SegmentAnythingClothSegmenter
from robokudo.annotators.laundry.cloth_shift import ClothShiftAnnotator
from robokudo.annotators.obstruction.obstruction_annotator import ObstructionAnnotator
from robokudo.annotators.obstruction.obstruction_finder import RobotFinder
from robokudo.annotators.outputs import AnnotatorOutputs
from robokudo.cas import CAS, CASViews
from robokudo.pipeline import Pipeline
from robokudo.types.camera import CameraObservation
from robokudo.types.cloth_shift import ClothShiftAnnotation
from robokudo.types.cv import ColorToDepthRatio
from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution

W, H = 640, 480
FOCAL = 320 / np.tan(1.0)  # hsr_description: 2 radians across
PERIOD = 1 / 15  # s between pictures at most


class HandCamera:
    """
    The RoboKudo pipeline of the hand camera.
    """

    def __init__(s, world, camera, capture):
        s.world, s.camera, s.capture = world, camera, capture
        s.fingers = ObstructionAnnotator()
        s.fingers.descriptor.parameters.finder = RobotFinder(
            margin=5, nearest_distance=0.01
        )
        s.shift = ClothShiftAnnotator()
        s.shift.descriptor.parameters.segmenter = SegmentAnythingClothSegmenter(
            model_file=Path(os.environ.get("MOBILE_SAM", "mobile_sam.pt"))
        )
        s.pipeline = Pipeline()
        s.pipeline.add_children([s.fingers, s.shift])
        s.pipeline.world = world
        Blackboard().get("annotator_output_pipeline_map_buffer").map[
            s.pipeline.name
        ] = AnnotatorOutputs()
        s.model = PinholeCameraModel(
            image_resolution=CameraResolution(width=W, height=H),
            focal_length_x=FOCAL,
            focal_length_y=FOCAL,
            principal_point=Point2Dimensional(x=W / 2, y=H / 2),
        )

    def look(s, t):
        """:return: the (x, y) by which the cloth lies elsewhere or None, the picture with the outline, and the seconds it took"""
        rgb = s.capture()
        X = s.world.compute_forward_kinematics_np(root=s.world.root, tip=s.camera.root)
        began = time.perf_counter()
        cas = CAS()
        cas.set(
            view_name=CASViews.COLOR_IMAGE, value=np.ascontiguousarray(rgb[..., ::-1])
        )
        cas.set(view_name=CASViews.COLOR_TO_DEPTH_RATIO, value=ColorToDepthRatio())
        cas.camera_observation = CameraObservation(
            camera=s.camera,
            effective_camera_model=s.model,
            world_T_camera=T(
                data=X, reference_frame=s.world.root, child_frame=s.camera.root
            ),
            timestamp_nanoseconds=int(t * 1e9),
        )
        s.pipeline.cas = cas
        s.fingers.update()
        s.shift.update()
        took = time.perf_counter() - began
        found = cas.filter_annotations_by_type(type_to_include=ClothShiftAnnotation)
        picture = s.shift.get_annotator_output_struct().image[..., ::-1].copy()
        return (found[0].shift.to_np()[:2] if found else None), picture, took


class HandGuide:
    """
    Moves the goals of one fold by what the hand camera sees, until the fingers close.
    """

    GOAL_SPEED = 0.15  # m/s, so Giskard never sees a jump
    AGREE = 0.003  # m within which two results in a row are believed

    def __init__(s, camera, stage, cloth, show):
        s.camera, s.stage, s.show = camera, stage, show
        camera.shift.expect_cloth(cloth=cloth)
        s.target = s.goal = np.zeros(2)
        s.pending, s.before, s.agreed, s.next, s.due = None, None, None, 0.0, 0.0
        s.log = []

    def is_grasping(s):
        return s.stage.closing_started()

    def __call__(s, t):
        if not s.stage.nodes or s.is_grasping():
            return
        if s.pending is None and t >= s.next:
            shift, picture, took = s.camera.look(t)
            s.pending, s.next = (t + took, t, shift, picture, took), t + PERIOD
        if s.pending and t >= s.pending[0]:
            _, taken, shift, picture, took = s.pending
            s.pending = None
            s.show(picture)
            s.log.append(
                (
                    round(taken, 3),
                    None
                    if shift is None
                    else [round(1000 * float(x), 1) for x in shift],
                    round(took, 3),
                )
            )
            if shift is not None:
                if s.before is not None and np.linalg.norm(shift - s.before) < s.AGREE:
                    s.target, s.agreed = (shift + s.before) / 2, t
                s.before = shift
        if t >= s.due:
            s.due = t + 0.025
            way = s.target - s.goal
            n = np.linalg.norm(way)
            if n > 5e-4:
                s.goal = s.goal + way * min(1.0, s.GOAL_SPEED * 0.025 / n)
                s.stage.shift = s.goal
                s.stage.work_out_again()

    def knows(s):
        """:return: whether two results agreed and the goals have caught up with them"""
        return s.agreed is not None and np.linalg.norm(s.target - s.goal) < 0.001
