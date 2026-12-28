"""
Runs the RoboKudo annotators of the T-shirt query (PR #122) on images of the HSR's head
camera.
"""

import os, cv2, numpy as np, torch, timeit
from pathlib import Path
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional as T,
)
from krrood_spatial_math.spatial_types_2_dimensional import Point2Dimensional
from py_trees.blackboard import Blackboard
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.laundry.cloth_edges import ClothEdgeAnnotator
from robokudo.annotators.laundry.tshirt_keypoint_estimator import (
    TShirtKeypointEstimator,
)
from robokudo.annotators.laundry.tshirt_keypoints import TShirtKeypointAnnotator
from robokudo.annotators.open_vocabulary_object_detection_annotator import (
    OpenVocabularyObjectDetectionAnnotator,
)
from robokudo.annotators.outputs import AnnotatorOutputPerPipelineMap, AnnotatorOutputs
from robokudo.annotators.plane import PlaneAnnotator
from robokudo.annotators.pointcloud_crop import PointcloudCropAnnotator
from robokudo.cas import CAS, CASViews
from robokudo.identifier import BBIdentifier
from robokudo.pipeline import Pipeline
from robokudo.types.camera import CameraObservation
from robokudo.types.cloth_edges import ClothEdgeAnnotation
from robokudo.types.cv import ColorToDepthRatio
from robokudo.types.scene import ObjectHypothesis
from robokudo.types.tshirt_keypoints import TShirtClassName, TShirtKeypointAnnotation
from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution

MODEL = Path(os.environ["GARMENT_KEYPOINT_MODEL"])
W, H = 640, 480
FOCAL = 320 / np.tan(1.01229 / 2)


def as_xtion(depth, rng):
    """
    The depth image as the HSR's Xtion measures it: noise growing with the square of the
    distance (Khoshelham, 2012), whole millimetres.
    """
    z = depth + rng.normal(size=depth.shape) * (
        0.0012 + 0.0019 * np.maximum(depth - 0.4, 0) ** 2
    )
    z = np.where((z > 0.4) & (z < 4.0), z, 0)
    return np.rint(z * 1000).astype(np.uint16)


class Perception:
    def __init__(s, world, camera, threshold=0.1, prompts=("a crumpled blue cloth",)):
        s.prompts = list(prompts)
        Blackboard().set(
            "annotator_output_pipeline_map_buffer", AnnotatorOutputPerPipelineMap()
        )
        s.world, s.camera, s.rng = world, camera, np.random.default_rng(0)
        d = OpenVocabularyObjectDetectionAnnotator.descriptor_type()
        d.parameters.classes = s.prompts
        d.parameters.precision_mode = True
        d.parameters.detection_threshold = threshold
        d.parameters.segment_anything_model_path = os.environ.get(
            "MOBILE_SAM", "mobile_sam.pt"
        )
        s.detect = OpenVocabularyObjectDetectionAnnotator(
            name="TShirtDetection", descriptor=d
        )
        kd = TShirtKeypointAnnotator.descriptor_type()
        kd.parameters.minimum_confidence = 0.1
        s.points = TShirtKeypointAnnotator(
            estimator=TShirtKeypointEstimator.from_directory(directory=MODEL),
            descriptor=kd,
        )
        net = s.detect.model.to("cuda")  # as in cram2 #1294

        def on_gpu(**k):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(**{a: b.to("cuda") for a, b in k.items()})
            for a in ("logits", "pred_boxes"):
                out[a] = out[a].float().cpu()
            return out

        s.detect.model = on_gpu
        c = PointcloudCropAnnotator.descriptor_type()
        q = c.parameters
        q.relative_to_world = True
        q.minimum_x, q.maximum_x = -0.57, 0.35
        q.minimum_y, q.maximum_y = -0.35, 1.18
        q.minimum_z, q.maximum_z = (
            0.5,
            0.95,
        )  # tables only: from some sides the floor is the larger plane
        s.crop = PointcloudCropAnnotator(name="TableHeightCrop", descriptor=c)
        s.plane, s.cloud, s.edges = (
            PlaneAnnotator(name="TShirtSurfacePlaneDetection"),
            ImagePreprocessorAnnotator(),
            ClothEdgeAnnotator(),
        )

    def run(s, a, cas):
        p = Pipeline()
        p.add_child(a)
        p.cas = cas
        p.world = s.world
        Blackboard().get("annotator_output_pipeline_map_buffer").map[p.name] = (
            AnnotatorOutputs()
        )
        t = timeit.default_timer()
        (a.compute if hasattr(a, "compute") else a.update)()
        s.times[a.name] = round(timeit.default_timer() - t, 2)
        o = a.get_annotator_output_struct()
        p.remove_child(a)
        return o

    def look(s, rgb, depth, world_T_camera):
        s.times = {}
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
        cas.camera_observation = CameraObservation(
            camera=s.camera,
            effective_camera_model=model,
            world_T_camera=T(
                data=world_T_camera,
                reference_frame=s.world.root,
                child_frame=s.camera.root,
            ),
            timestamp_nanoseconds=0,
        )
        s.run(s.cloud, cas)
        s.run(s.crop, cas)
        s.run(s.plane, cas)
        s.run(s.detect, cas)
        found = [h for h in cas.annotations if isinstance(h, ObjectHypothesis)]
        r = dict(
            detections=[
                (
                    h.annotations[0].confidence,
                    [
                        h.roi.roi.pos.x,
                        h.roi.roi.pos.y,
                        h.roi.roi.width,
                        h.roi.roi.height,
                    ],
                )
                for h in found
            ],
            keypoints={},
            edges=None,
            image=rgb.copy(),
        )
        if not found:
            return r
        best = max(found, key=lambda h: h.annotations[0].confidence)
        best.annotations[0].classname = TShirtClassName.T_SHIRT
        cas.annotations = [
            a
            for a in cas.annotations
            if not isinstance(a, ObjectHypothesis) or a is best
        ]
        b = best.roi.roi
        s.run(s.points, cas)
        s.run(s.edges, cas)
        [k] = [a for a in best.annotations if isinstance(a, TShirtKeypointAnnotation)]
        [e] = [a for a in best.annotations if isinstance(a, ClothEdgeAnnotation)]
        im = rgb.copy()
        cv2.rectangle(
            im,
            (b.pos.x, b.pos.y),
            (b.pos.x + b.width, b.pos.y + b.height),
            (255, 255, 255),
            1,
        )
        for x in e.edges:
            a_, b_ = (
                (
                    lambda q: (
                        int(q[0] / q[2] * FOCAL + W / 2),
                        int(q[1] / q[2] * FOCAL + H / 2),
                    )
                )((np.linalg.inv(world_T_camera) @ p.to_np())[:3])
                for p in (x.start, x.end)
            )
            cv2.line(im, a_, b_, (60, 230, 60), 2)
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
            box=(b.pos.x, b.pos.y, b.width, b.height),
            confidence=best.annotations[0].confidence,
            mask=best.roi.mask,
        )
        return r
