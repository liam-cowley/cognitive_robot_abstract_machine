"""
The HSR as SemDT holds it, posed as in a recorded picture.
"""

import numpy as np, cv2, glob, os
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import Camera
from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
from krrood_spatial_math.spatial_types_2_dimensional import Point2Dimensional
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional as T,
)
from robokudo.types.camera import CameraObservation
from robokudo.annotators.obstruction.robot_silhouette import RobotSilhouette

world = World.create_with_root_body(root_body_name="map")
robot = RobotSpecification(semantic_annotation_type=HSRB).spawn(world=world)
C = {c.name.name: c for c in world.connections if hasattr(c, "raw_dof")}


class Visual(RobotSilhouette):
    """
    The same with the shapes that are drawn, not those collisions are checked with.
    """

    def __post_init__(s):
        s._body_T_corners = {
            b: np.asarray(b.visual.combined_mesh.triangles)
            for b in s.robot.bodies
            if b.visual
        }


silhouettes = dict(collision=RobotSilhouette(robot=robot), visual=Visual(robot=robot))


def load(f):
    q = np.load(f + ".npz", allow_pickle=True)
    return cv2.imread(f + ".png"), q["depth"], dict(q["joints"]), q["X"], q["K"]


def observation(joints, X, K, w=640, h=480):
    for n, v in joints.items():
        if n in C:
            C[n].position = float(v)
    world.notify_state_change()
    X = world.compute_forward_kinematics_np(root=world.root, tip=robot.root) @ X
    k = np.asarray(K).reshape(3, 3)
    cm = PinholeCameraModel(
        image_resolution=CameraResolution(width=w, height=h),
        focal_length_x=float(k[0, 0]),
        focal_length_y=float(k[1, 1]),
        principal_point=Point2Dimensional(x=float(k[0, 2]), y=float(k[1, 2])),
    )
    b = Body(name=PrefixedName(name="cam"))
    return CameraObservation(
        camera=Camera(name=PrefixedName(name="cam"), root=b, camera_model=cm),
        effective_camera_model=cm,
        world_T_camera=T(data=X, reference_frame=world.root, child_frame=b),
        timestamp_nanoseconds=0,
    )
