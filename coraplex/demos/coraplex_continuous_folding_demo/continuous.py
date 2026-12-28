"""
RoboKudo in continuous mode: one analysis engine without queries whose behaviour tree
starts over as soon as it is through, from the start of the demo to its end.

The camera is the HSR's simulated head camera. A picture taken at t is known at t + the
time RoboKudo really took for it.
"""

import timeit
from dataclasses import dataclass
import numpy as np, torch, cv2
from py_trees.common import Status
from py_trees.blackboard import Blackboard
import perception
from perception import *
from robokudo.analysis_engine import AnalysisEngineInterface
from robokudo.annotators.collection_reader import (
    CollectionReaderAnnotator,
    CollectionReaderDescriptor,
    CollectionReaderParameters,
)
from robokudo.annotators.core import BaseAnnotator
from robokudo.idioms import non_query_pipeline_init
from robokudo.io.camera_interface import CameraInterface
from robokudo.io.frame_not_read import FrameNotRead


class SimulatedHeadCamera(CameraInterface):
    """
    Hands RoboKudo the newest picture of the simulated camera, once.
    """

    def __init__(s, camera_configuration):
        super().__init__(camera_configuration)
        s.frame = None
        s.rng = np.random.default_rng(0)

    def read_new_frame(s, *, world):
        if s.frame is None:
            return FrameNotRead.NOTHING_NEW
        (rgb, depth, X, t), s.frame = s.frame, None
        cas = CAS()
        cas.set(
            view_name=CASViews.COLOR_IMAGE, value=np.ascontiguousarray(rgb[..., ::-1])
        )
        cas.set(view_name=CASViews.DEPTH_IMAGE, value=as_xtion(depth, s.rng))
        cas.set(view_name=CASViews.COLOR_TO_DEPTH_RATIO, value=ColorToDepthRatio())
        model = PinholeCameraModel(
            image_resolution=CameraResolution(width=W, height=H),
            focal_length_x=FOCAL,
            focal_length_y=FOCAL,
            principal_point=Point2Dimensional(x=W / 2, y=H / 2),
        )
        camera = s.camera_configuration
        cas.camera_observation = CameraObservation(
            camera=camera,
            effective_camera_model=model,
            world_T_camera=T(
                data=X, reference_frame=world.root, child_frame=camera.root
            ),
            timestamp_nanoseconds=int(t * 1e9),
        )
        return cas


@dataclass(kw_only=True, eq=False)
class KeepTheTShirt(BaseAnnotator):
    """
    Keeps the most certain detection.
    """

    def update(s):
        cas = s.get_cas()
        found = [h for h in cas.annotations if isinstance(h, ObjectHypothesis)]
        if not found:
            return Status.FAILURE
        best = max(found, key=lambda h: h.annotations[0].confidence)
        best.annotations[0].classname = TShirtClassName.T_SHIRT
        cas.annotations = [
            a
            for a in cas.annotations
            if not isinstance(a, ObjectHypothesis) or a is best
        ]
        return Status.SUCCESS


class FoldingEngine(AnalysisEngineInterface):
    """
    Finds the T-shirt on the table, its keypoints and its edges in every picture, asked
    by nobody.
    """

    def __init__(s, annotators, camera):
        s.annotators = annotators
        s.reader = CollectionReaderAnnotator(
            descriptor=CollectionReaderDescriptor(
                parameters=CollectionReaderParameters(
                    camera_configuration=camera,
                    camera_interface_type=SimulatedHeadCamera,
                )
            )
        )

    def name(s):
        return "folding_continuous"

    def implementation(s):
        p = Pipeline("ContinuousFoldingPipeline")
        p.add_children([non_query_pipeline_init(), s.reader, *s.annotators])
        return p


class ContinuousPerception(Perception):
    def __init__(s, world, camera, **k):
        super().__init__(world, camera, **k)
        s.engine = FoldingEngine(
            [s.cloud, s.crop, s.plane, s.detect, KeepTheTShirt(), s.points, s.edges],
            camera,
        )
        s.pipeline = s.engine.implementation()
        s.pipeline.world = world
        Blackboard().get("annotator_output_pipeline_map_buffer").map[
            s.pipeline.name
        ] = AnnotatorOutputs()
        s.pipeline.setup()
        s.passes = 0
        s.found = 0
        s.times = {}

    def look(s, rgb, depth, world_T_camera, t=0.0):
        """:return: the result of one pass of the tree, ticked until it is through, as the camera sees it"""
        start = timeit.default_timer()
        s.engine.reader.camera_interface.frame = (rgb, depth, world_T_camera, t)
        while True:
            s.pipeline.tick_once()
            if s.pipeline.status != Status.RUNNING:
                break
            s.pipeline.status == Status.RUNNING and __import__("time").sleep(0.0005)
        s.times = {"pass": timeit.default_timer() - start}
        s.passes += 1
        cas = s.pipeline.cas
        r = dict(
            keypoints={},
            edges=None,
            image=rgb.copy(),
            depth=depth,
            world_T_camera=world_T_camera,
            t=t,
            took=s.times["pass"],
            tree=s.pipeline,
        )
        if s.pipeline.status != Status.SUCCESS:
            r["failed_at"] = next(
                (c.name for c in s.pipeline.children if c.status == Status.FAILURE),
                None,
            )
            return r
        s.found += 1
        best = next(h for h in cas.annotations if isinstance(h, ObjectHypothesis))
        b = best.roi.roi
        [k] = [a for a in best.annotations if isinstance(a, TShirtKeypointAnnotation)]
        e = next(
            (a for a in best.annotations if isinstance(a, ClothEdgeAnnotation)), None
        )
        im = rgb.copy()
        cv2.rectangle(
            im,
            (b.pos.x, b.pos.y),
            (b.pos.x + b.width, b.pos.y + b.height),
            (255, 255, 255),
            1,
        )
        inv = np.linalg.inv(world_T_camera)
        px = lambda q: (
            int(q[0] / q[2] * FOCAL + W / 2),
            int(q[1] / q[2] * FOCAL + H / 2),
        )
        for x in e.edges if e else []:
            cv2.line(
                im,
                *(px((inv @ p.to_np())[:3]) for p in (x.start, x.end)),
                (60, 230, 60),
                2,
            )
        for q in k.keypoints:
            c = (q.pixel.x, q.pixel.y)
            cv2.circle(im, c, 6, (255, 60, 60), -1)
            cv2.circle(im, c, 6, (0, 0, 0), 1)
            cv2.putText(
                im,
                q.position.keypoint.value.replace("waist", "hem"),
                (c[0] + 7, c[1] - 5),
                0,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        r.update(
            keypoints={
                q.position.keypoint.value: (
                    *q.position.point.to_np()[:3],
                    q.position.confidence,
                )
                for q in k.keypoints
            },
            edges=e,
            image=im,
        )
        return r
