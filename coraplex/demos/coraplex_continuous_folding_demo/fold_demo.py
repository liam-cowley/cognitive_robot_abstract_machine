"""
Folds a T-shirt lying on the desk beside the washing machine twice and pushes it into a
corner, holding it by friction while RoboKudo keeps looking.

See README.md for how to run it.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import sys, json, math, time, pickle
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
import cv2, imageio.v2 as imageio, mujoco, numpy as np, trimesh
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.composite.folding import (
    AcrossLine,
    FoldMove,
    FoldStage,
    FoldStageAction,
    FoldingMotion,
    GarmentPoint,
    OntoPoint,
    TwoFoldAction,
)
from coraplex.robot_plans.actions.core.navigation import LookAtAction, NavigateAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.composites import Parallel
from cramph.monitors import CountSimulationTimeSeconds, TickCounter
from semantic_digital_twin.datastructures.definitions import (
    GripperState,
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.adapters.multi_sim import MujocoCamera
from semantic_digital_twin.robots.hsrb import HSRBHandCamera, HSRBHeadRGBDCamera
from semantic_digital_twin.semantic_annotations.semantic_annotations import Table
from krrood_spatial_math.spatial_types import Pose3Dimensional
from continuous import ContinuousPerception as Perception, W as CW, H as CH
import shape
from nearest_view import Views, ARM as ARM_JOINTS, HEAD as HEAD_JOINTS, BASE
from scipy.spatial import ConvexHull
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue
from cramph.statechart import Statechart
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood_image.color import Color
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional as T,
    Point3Dimensional as P,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    TShirt,
    TShirtLandmark,
    TShirtLandmarkPosition,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.cloth import ClothSheet, GarmentFile
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Mesh, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

DATA = Path(os.environ["FOLD_DEMO_DATA"])
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
MODE = sys.argv[2] if len(sys.argv) > 2 else "fold"
SIZE = float(os.environ.get("SIZE", 0.68))
SX, SY = 0.92 * SIZE, 0.87 * SIZE
OVER = float(os.environ.get("OVER", 0.04))
ROT = math.radians(float(os.environ.get("ROT", 0)))
WALL = -0.335
SUB = int(os.environ.get("SUB", 1))
DT = float(os.environ.get("DT", 1e-3))
LAYOUT = json.loads(
    Path(
        os.environ.get("LANDMARKS", Path(__file__).with_name("t_shirt_landmarks.json"))
    ).read_text()
)
PINCH_RADIUS = 0.03

# scene
world = World()


def body(name, boxes, color, xyz=(0, 0, 0), collide=True):
    b = Body(name=PrefixedName(name=name))
    shapes = ShapeCollection(
        shapes=[
            Box(
                origin=T.from_xyz_rpy(x=c[0], y=c[1], z=c[2], reference_frame=b),
                scale=Scale(x=s[0], y=s[1], z=s[2]),
                color=color,
            )
            for c, s in boxes
        ],
        reference_frame=b,
    )
    b.visual = shapes
    if collide:
        b.collision = shapes
    world.add_connection(
        connection=FixedConnection(
            parent=world.root,
            child=b,
            parent_T_connection_expression=T.from_xyz_rpy(
                x=xyz[0], y=xyz[1], z=xyz[2], reference_frame=world.root
            ),
        )
    )
    return b


with world.modify_world():
    world.add_body(body=Body(name=PrefixedName(name="table_corner")))
# the lab, laid out around the corner of the desk the T-shirt lies at: x along its short free end towards the room, y along its long free side towards the washing machine
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Desk,
    WashingMachine,
)

lab = KitchenEnvironment().create_world()
[dining] = lab.get_semantic_annotations_by_type(semantic_annotation_type=Desk)
[machine] = lab.get_semantic_annotations_by_type(
    semantic_annotation_type=WashingMachine
)
m_ = dining.root.collision.combined_mesh
X_ = lab.compute_forward_kinematics_np(root=lab.root, tip=dining.root)
c_ = m_.vertices @ X_[:3, :3].T + X_[:3, 3]
TOP = float(c_[:, 2].max())
CORNER = (float(c_[:, 0].max()), float(c_[:, 1].min()))
print("table", c_.min(0).round(3), c_.max(0).round(3), "top", round(TOP, 4), flush=True)
lab_T_corner = np.array(
    [[1.0, 0, 0, CORNER[0]], [0, 1, 0, CORNER[1]], [0, 0, 1, 0], [0, 0, 0, 1]]
)
corner_T_lab = np.linalg.inv(lab_T_corner)
lab_root = lab.root
with world.modify_world():
    world.merge_world(
        other=lab,
        root_connection=FixedConnection(
            parent=world.root,
            child=lab_root,
            parent_T_connection_expression=T(
                data=corner_T_lab, reference_frame=world.root
            ),
        ),
    )
table = dining.root
TABLE = table.name.name
robot = RobotSpecification(semantic_annotation_type=HSRB).spawn(world=world)
X0 = (1.0, -1.1, math.pi / 2)
robot.root.parent_connection.origin = T.from_xyz_rpy(
    x=X0[0], y=X0[1], yaw=X0[2], reference_frame=world.root, child_frame=robot.root
)
world.notify_state_change()
[arm] = robot.all_arms
# the T-shirt, its triangles split so it bends finely
SHIRT = str(OUT / "t_shirt.obj")
m_ = trimesh.load(
    DATA / ("shirt_%s.obj" % os.environ.get("POINTS", "50000")), process=False
)
m_.apply_scale(SIZE)
m_.export(SHIRT)
TRIAL = int(os.environ.get("TRIAL", 0))
luck = np.random.default_rng(TRIAL)
off = (
    luck.normal(0, [0.012, 0.008, math.radians(2.0)]) if TRIAL else np.zeros(3)
)  # nobody lays a T-shirt out the same way twice
lay = (
    T.from_xyz_rpy(
        x=OVER - 0.35 * SIZE + off[1],
        y=0.2 + off[0],
        z=TOP + 0.004,
        yaw=math.pi - ROT + off[2],
    ).to_np()
    @ T.from_xyz_rpy(x=-0.35 * SIZE).to_np()
)
w_ = m_.vertices @ lay[:3, :3].T + lay[:3, 3]
MOVE = float(os.environ.get("AT", 0.62)) - (w_[:, 1].min() + w_[:, 1].max()) / 2
lay[1, 3] += MOVE + off[0]
CY = float(os.environ.get("AT", 0.62))  # in the middle of the desk
print(
    "trial",
    TRIAL,
    "laid out off by cm %s and %.1f degrees"
    % ((100 * off[:2]).round(1), math.degrees(off[2])),
    flush=True,
)
from semantic_digital_twin.semantic_annotations.qualities.quality import (
    PhysicalThickness,
    Quality,
)

BEND = float(os.environ.get("BEND", 6.5e-7))
thin = PhysicalThickness.cotton.value.center() * (BEND / 5.633e-6) ** (
    1 / 3
)  # bends as easily as measured cotton jersey, 0.7 to 1.6e-6 N m
sheet = ClothSheet(
    name="t_shirt_cloth",
    thickness=PhysicalThickness(value=Quality.closed_range(lower=thin, upper=thin)),
    surface=Mesh(filename=SHIRT, origin=T(data=lay)),
    mass=0.17 * trimesh.load(SHIRT, process=False).area,
    color=Color.from_red_green_blue(red=0.16, green=0.36, blue=0.72),
)
start = np.asarray(sheet.starting_surface.vertices)
with world.modify_world():
    shirt = TShirt.create_with_new_body_in_world(name="t_shirt", world=world)
    MODE == "reach" or world.add_simulator_property(simulator_property=sheet)
g = ((start - lay[:3, 3]) @ lay[:3, :3])[:, :2]
VERTEX = {
    TShirtLandmark(n): int(
        np.argmin(np.linalg.norm(g - np.array(p) * [SX, SY], axis=1))
    )
    for n, p in LAYOUT.items()
}
print(
    "cloth points",
    len(start),
    "triangles",
    len(sheet.starting_surface.faces),
    "size",
    np.ptp(start, axis=0).round(2),
    "x",
    start[:, 0].min().round(2),
    start[:, 0].max().round(2),
    "y",
    start[:, 1].min().round(2),
    start[:, 1].max().round(2),
    flush=True,
)
[camera] = world.get_semantic_annotations_by_type(
    semantic_annotation_type=HSRBHeadRGBDCamera
)
mount = MujocoCamera.mount(camera=camera)
[hand_camera] = world.get_semantic_annotations_by_type(
    semantic_annotation_type=HSRBHandCamera
)
hand_mount = MujocoCamera.mount(camera=hand_camera)
LOOKS_ALWAYS = os.environ.get("LOOKS", "between") == "always"
LOOKS_NEEDED = int(os.environ.get("LOOKS_NEEDED", 2 if LOOKS_ALWAYS else 5))
HAND_CAMERA = os.environ.get("HAND_CAMERA", "1") == "1" and not LOOKS_ALWAYS
HEAD_OFF = np.array(
    json.loads(os.environ.get("HEAD_OFF", "[0, 0]"))
)  # m by which the head camera takes itself to be elsewhere, as after a poor calibration
if "FAST" in os.environ:
    import recorded_steps
from physics_simulators.nedo_cloth_engine import NedoClothEngine

TABLE_FRICTION, FINGER_FRICTION, CLOTH_FRICTION = (
    float(os.environ.get(n, v))
    for n, v in (
        ("TABLE_FRICTION", 0.25),
        ("FINGER_FRICTION", 0.6),
        ("CLOTH_FRICTION", 0.5),
    )
)  # treated smooth wood; cotton on rubber; cotton on cotton
if "BODYFRIC" in os.environ:
    import dataclasses

    describe = NedoClothEngine._describe_cloths

    def described(self):
        m = describe(self)
        return dataclasses.replace(
            m,
            material=dataclasses.replace(
                m.material, friction=float(os.environ["BODYFRIC"])
            ),
        )

    NedoClothEngine._describe_cloths = described
FRICTION = "PINS" not in os.environ
GRIP_TORQUE = float(os.environ.get("GRIP_TORQUE", 2.0))
GRIP_DAMPING = float(
    os.environ.get("GRIP_DAMPING", 3.0)
)  # the finger motor closes with this torque, in N m, as the HSR does in its force mode
engine = (
    None
    if MODE == "reach"
    else NedoClothEngine(
        checkpoint_path=Path(os.environ["NEDO_CHECKPOINT"]),
        compiles_device_graph="FAST" in os.environ,
        iterations=int(os.environ.get("ITER", 20)),
        step_size=float(os.environ.get("CLOTH_STEP", 1 / 450)),
        shear_stiffness=float(os.environ.get("STRETCH", 50)),
        area_stiffness=float(os.environ.get("AREA", 50)),
        pushes_bodies=FRICTION,
        friction=CLOTH_FRICTION,
        friction_of_bodies={}
        if "UNIFORM" in os.environ
        else {
            TABLE: TABLE_FRICTION,
            **{
                b.name.name: FINGER_FRICTION
                for b in world.bodies
                if b.name.name.startswith("hand_") and b.collision
            },
        },
    )
)
sim = MujocoSim(
    world=world,
    headless=True,
    step_size=DT,
    cloth_engine=engine,
    integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
)
sim.start_stepped_simulation()
S = sim.simulator
camera.root.simulator_additional_properties.remove(mount)
S._mj_spec.worldbody.add_light(
    name="ceiling_lamp",
    pos=[-0.3, -0.5, 2.7],
    dir=[0.15, 0.25, -1],
    diffuse=[0.55, 0.54, 0.50],
    specular=[0.1, 0.1, 0.1],
    ambient=[0.05, 0.05, 0.05],
    cutoff=80,
    exponent=1,
    castshadow=True,
)
for b_ in S._mj_spec.bodies:  # rubber fingertips slide on the smooth desk as well
    if b_.name == TABLE or b_.name.startswith("hand_"):
        for g_ in b_.geoms:
            g_.friction[0] = (
                float(os.environ.get("RUBBER_ON_WOOD", 0.4))
                if b_.name != TABLE
                else TABLE_FRICTION
            )
if "TUG" in os.environ:
    b_ = S._mj_spec.worldbody.add_body(name="somebody", pos=[-3, -3, -1], mocap=True)
    b_.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.022, 0, 0],
        rgba=[0.9, 0.7, 0.55, 1],
        contype=0,
        conaffinity=0,
    )
for e_ in list(
    S._mj_spec.excludes
):  # the fingers stop each other when nothing is between them
    if {e_.bodyname1, e_.bodyname2} == {"hand_l_distal_link", "hand_r_distal_link"}:
        S._mj_spec.delete(e_)
S._recompile()
TOOL_NAME = [
    n for n in S.get_all_body_names().result if n.endswith("hand_gripper_tool_frame")
][0]


# video: the scene from across the table, with a view from above
class Video:
    def __init__(s, path, w=1280, h=720, fps=25):
        s.w, s.h, s.fps = w, h, fps
        s.model = None
        s.r = None
        s.text = ""
        s.next = 0.0
        s.seen = None
        s.cams = []
        for look, d, az, el in (
            ((-0.05, CY - 0.05, 0.78), 2.3, 125, -38),
            ((-0.18, CY, 0.75), 1.2, 180, -89),
        ):
            c = mujoco.MjvCamera()
            c.type = mujoco.mjtCamera.mjCAMERA_FREE
            c.lookat[:] = look
            c.distance, c.azimuth, c.elevation = d, az, el
            s.cams.append(c)

    def frame(s):
        m, d = S._mj_model, S._mj_data
        if s.model is not m:
            m.vis.global_.offwidth, m.vis.global_.offheight = s.w, s.h
            m.vis.headlight.ambient[:] = 0.22
            m.vis.headlight.diffuse[:] = 0.28
            m.vis.headlight.specular[:] = 0.05
            if s.r:
                s.r.close()
            s.r = mujoco.Renderer(m, s.h, s.w)
            s.model = m
        s.r.update_scene(d, camera=s.cams[0])
        a = s.r.render().copy()
        s.r.update_scene(d, camera=s.cams[1])
        b = cv2.resize(s.r.render(), (426, 240), interpolation=cv2.INTER_AREA)
        a[14:254, s.w - 440 : s.w - 14] = b
        cv2.rectangle(a, (s.w - 440, 14), (s.w - 14, 254), (255, 255, 255), 2)
        if s.seen is not None:
            c = cv2.resize(s.seen, (426, 320), interpolation=cv2.INTER_AREA)
            a[266:586, s.w - 440 : s.w - 14] = c
            cv2.rectangle(a, (s.w - 440, 266), (s.w - 14, 586), (255, 255, 255), 2)
            cv2.putText(
                a,
                "head camera with RoboKudo keypoints and edges",
                (s.w - 434, 582),
                0,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        t = f"t = {d.time:5.1f} s   {s.text}"
        for c, k in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(a, t, (20, 42), 0, 0.85, c, k, cv2.LINE_AA)
        return a

    def record(s):
        """
        Keeps this moment, to draw it again from elsewhere.
        """
        if engine is None:
            return
        d = S._mj_data
        s.kept = getattr(s, "kept", None) or open(OUT / "cloth.i16", "wb")
        s.moments = getattr(s, "moments", [])
        np.rint((engine.positions - [0.23, 0.33, 0.8]) * 32000).clip(
            -32767, 32767
        ).astype(np.int16).tofile(s.kept)
        s.moments.append(
            (
                d.time,
                d.qpos.copy(),
                (s.text, *getattr(s, "count", (0, 0.0))),
                None if s.seen is None else id(s.seen),
            )
        )
        s.pictures = getattr(s, "pictures", {})
        s.pictures[None if s.seen is None else id(s.seen)] = s.seen

    def tick(s):
        if S._mj_data.time >= s.next:
            s.record()
            s.next = S._mj_data.time + 1 / s.fps - 1e-9


video = Video(OUT / "fold.mp4")


class NothingPinched(Exception):
    pass


class SlippedOut(Exception):
    pass


class Touched(Exception):
    pass


GRASP = world.transform(
    spatial_object=arm.end_effector.tool_P_grasp_when_closed,
    target_frame=arm.end_effector.tool_frame,
).to_np()[:3]
PINNED = float(os.environ.get("PINNED", 0.02))
print("fingers meet at", GRASP.round(3), flush=True)
sight = None
state = dict(stage=None, phase=0, doing="")
log = dict(folds=[], looks=[])
wall = time.time()
step = S.step


def over(n):
    return n.life_cycle_state not in (
        LifeCycleValue.NOT_STARTED,
        LifeCycleValue.RUNNING,
    )


HAND = [
    b.name.name for b in world.bodies if b.name.name.startswith("hand_") and b.collision
]
TIPS = ("hand_l_distal_link", "hand_r_distal_link")


def motor(closes):
    """
    Closes the fingers with a constant torque until something between them pushes back
    as strongly, or gives the motor back to its position servo.
    """
    m = S._mj_model
    a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "hand_motor_joint_servo")
    k = state.setdefault(
        "servo", (m.actuator_gainprm[a].copy(), m.actuator_biasprm[a].copy())
    )
    m.actuator_gainprm[a], m.actuator_biasprm[a] = k
    if closes:
        m.actuator_gainprm[a] = 0
        m.actuator_biasprm[a] = 0
        m.actuator_biasprm[a][[0, 2]] = -GRIP_TORQUE, -GRIP_DAMPING
    else:  # the servo takes over from where the fingers are, so they do not jump
        q = float(S._mj_data.joint("hand_motor_joint").qpos[0])
        S._mj_data.ctrl[a] = q
        [c] = [c for c in world.connections if c.name.name == "hand_motor_joint"]
        sim.synchronizer._position_set_points[c.raw_dof.id] = q
        sim.synchronizer._sent_controls.pop("hand_motor_joint_servo", None)


def squeeze():
    return [float(np.linalg.norm(engine.pressing_force(body_name=b))) for b in TIPS]


def between():
    """
    How many points of the cloth lie between the fingertips.
    """
    d, m = S._mj_data, S._mj_model
    X = world.compute_forward_kinematics_np(
        root=world.root, tip=arm.end_effector.tool_frame
    )
    return int(
        (
            np.linalg.norm(engine.positions - (X[:3, :3] @ GRASP + X[:3, 3]), axis=1)
            < 0.02
        ).sum()
    )


def hook():
    st = state["stage"]
    m, d = S._mj_model, S._mj_data
    if st is not None and st.nodes:
        if FRICTION and engine is not None:
            if (
                state["phase"] == 0
                and state.get("closing") is not st
                and st.nodes[2].life_cycle_state == LifeCycleValue.RUNNING
            ):
                state["closing"] = st
                motor(True)
                state["grips"] = []
                state["empty"] = 0
            if (
                state.get("closing") is st
                and state["phase"] < 2
                and d.time >= state.get("sense", 0)
            ):
                state["sense"] = d.time + 0.05
                state["grips"].append(
                    (
                        round(d.time, 2),
                        *np.round(squeeze(), 1).tolist(),
                        between(),
                        round(float(d.joint("hand_motor_joint").qpos[0]), 3),
                    )
                )
                state["empty"] = (
                    state["empty"] + 1
                    if state["phase"] == 1 and max(state["grips"][-1][1:3]) < 0.3
                    else 0
                )
            if state["phase"] == 1 and state["empty"] >= 5:
                raise SlippedOut()
        if state["phase"] == 0 and over(st.nodes[2]):
            state["phase"] = 1
            if engine is not None and FRICTION:
                print(
                    "t=%.1f fingers closed, squeeze with %.1f and %.1f N, %d points of the cloth between them"
                    % (d.time, *squeeze(), between()),
                    flush=True,
                )
            elif engine is not None:
                pins = S.pin_flex_vertices(
                    flex_name=sheet.name,
                    body_name=TOOL_NAME,
                    body_P_centre=GRASP,
                    radius=PINNED,
                ).result
                n = 0 if pins is None else len(pins)
                q = engine.positions[pins] if n else None
                print(
                    "t=%.1f fingers closed on %d points of the cloth" % (d.time, n),
                    ""
                    if q is None
                    else "spread cm %s" % (100 * np.ptp(q, axis=0)).round(1),
                    flush=True,
                )
                state["held"] = n
                if n < 15:
                    S.unpin_flex_vertices(flex_name=sheet.name)
                    raise NothingPinched()
        elif (
            state["phase"] == 1
            and st.nodes[-2].life_cycle_state != LifeCycleValue.NOT_STARTED
        ):
            state["phase"] = 2
            print("t=%.1f fingers open" % d.time, flush=True)
            if engine is not None and FRICTION:
                motor(False)
                print(
                    "  tips press (t, N, lowered mm, above the table mm)",
                    getattr(st, "pressed", [])[::3],
                    flush=True,
                )
                print(
                    "  grip (t, N left, N right, points, motor)",
                    state["grips"][::4],
                    flush=True,
                )
            elif engine is not None:
                S.unpin_flex_vertices(flex_name=sheet.name)
    if sight:
        sight(d.time)
    for f in state.get("each_step", ()):
        f(d.time)
    step()
    video.tick()
    if twin:
        twin.follow(d.time)
        p_ = (state["phase"], id(st))
        if state["phase"] == 1 and state.get("told") != p_:
            print("  twin t=%.1f: %s" % (d.time, twin("grip")), flush=True)
        elif state["phase"] != 1 and state.get("told", (0,))[0] == 1:
            twin("release")
            print("  twin t=%.1f: let go" % d.time, flush=True)
        state["told"] = p_
        g_ = state.get("slide")
        f_ = getattr(g_, "forces", None) if g_ else None
        if (
            g_
            and f_ is not None
            and len(f_)
            and f_[-1][1] > 1
            and not state.get("pushes")
        ):
            state["pushes"] = True
            print("  twin t=%.1f, pushes: %s" % (d.time, twin("press")), flush=True)
        elif not g_ and state.get("pushes"):
            state["pushes"] = False
            twin("lift")
    if d.time > float(os.environ.get("UNTIL", 1e9)):
        raise SystemExit(0)


S.step = hook
SPENT = {}


def timed(name, f):
    def g(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            SPENT[name] = SPENT.get(name, 0) + time.perf_counter() - t

    return g


raw_step, step = step, None
step = timed("robot physics and cloth", raw_step)
engine.advance = timed("cloth", engine.advance)
video.tick = timed("recording", video.tick)


class Executor(PhysicallySimulatedPlanExecutor):
    """
    Drives the robot with the controller Giskard has on the real HSR.
    """

    def create_qp_controller_config(self):
        return QPControllerConfig(
            target_frequency=40, braking_time=timedelta(seconds=0.35), verbose=False
        )


def run(*nodes):
    ctx = StatechartContext.with_extensions(
        world=world,
        extensions=[RobotAccess(robot=robot), StatementGrounding(sampling_seed=1)],
    )
    ex = Executor(context=ctx, simulation=sim)
    ex.simulation_time_per_action = timedelta(seconds=300)
    chart = Statechart(context=ctx)
    chart.add_node(node=Sequence(nodes=list(nodes)))
    ex.compile(statechart=chart)
    ex.execute()


LM = TShirtLandmark
w_ = start
near = w_[(w_[:, 0] < -0.2)]
print(
    "side of the shirt at x",
    {
        x: round(100 * float(near[abs(near[:, 0] - x) < 0.004][:, 1].min()), 1)
        for x in (-0.21, -0.25, -0.29, -0.33, -0.37)
    },
    "cm; hem at",
    near[:, 0].min().round(3),
    "CY",
    round(CY, 3),
    flush=True,
)
READY = {
    "arm_lift_joint": 0.62,
    "arm_flex_joint": -2.1,
    "arm_roll_joint": 0.0,
    "wrist_flex_joint": 0.53,
    "wrist_roll_joint": 1.57,
}
ABOVE = {
    "arm_lift_joint": 0.64,
    "arm_flex_joint": -1.7,
    "arm_roll_joint": 0.0,
    "wrist_flex_joint": -0.75,
    "wrist_roll_joint": 0.0,
}
LOOKING = {"arm_flex_joint": -2.57, "arm_roll_joint": 0.0, "wrist_flex_joint": -1.3}


def joints(goal, threshold=0.06):
    c = [next(c for c in robot.connections if c.name.name == n) for n in goal]
    return JointPositionList(
        goal_state=JointState(connections=c, target_values=list(goal.values())),
        threshold=threshold,
    )


from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList

eyes = (
    None if MODE == "reach" or __name__ != "__main__" else Perception(world, camera)
)  # the twin only simulates


def look(name):
    """
    Takes a picture from where the robot stands and has RoboKudo find the T-shirt, its
    keypoints and its edges in it.
    """
    video.text = "looks: " + name
    sim.step_simulation(duration=timedelta(seconds=0.1))
    o = picture()
    took = sum(eyes.times.values())
    imageio.imwrite(OUT / f"look_{name.replace(' ', '_')}.png", o["image"])
    video.seen = o["image"]
    sim.step_simulation(duration=timedelta(seconds=round(took, 3)))
    print(
        "look",
        name,
        {
            k: (np.round(v[:2], 3).tolist(), round(v[3], 2))
            for k, v in o["keypoints"].items()
        },
        "took %.2f s" % took,
        flush=True,
    )
    log["looks"].append(
        dict(
            name=name,
            t=round(S._mj_data.time, 1),
            seconds=round(took, 2),
            keypoints={
                k: [round(float(x), 3) for x in v] for k, v in o["keypoints"].items()
            },
        )
    )
    return o


class TwinClient:
    """
    The 2,000-point T-shirt simulated in another process; hears only what a real robot
    could tell it.
    """

    def __init__(s):
        import subprocess
        from multiprocessing.connection import Client

        s.address = str(OUT / "twin.sock")
        Path(s.address).unlink(missing_ok=True)
        s.log = open(OUT / "twin.log", "w")
        s.process = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).with_name("twin_server.py")),
                str(OUT) + "_twin",
                s.address,
            ],
            env={
                **os.environ,
                "POINTS": os.environ.get("TWIN_POINTS", "2000"),
                "FAST": "1",
                "ITER": "10",
                "CLOTH_STEP": str(1 / 300),
                "TRIAL": "0",
                "TABLE_FRICTION": "1",
                "STRETCH": "25",
                "AREA": "25",
            },
            stdout=s.log,
            stderr=s.log,
        )
        for _ in range(600):
            if Path(s.address).exists():
                break
            if s.process.poll() is not None:
                raise SystemExit("the twin did not start")
            time.sleep(0.5)
        s.c = Client(s.address, family="AF_UNIX")
        s.placed = False
        s.next = 0.0
        s.gain = np.ones(3)
        s.kept = []

    def __call__(s, name, *a):
        s.c.send((name, a))
        r_ = s.c.recv()
        if isinstance(r_, Exception):
            raise RuntimeError("twin: %r" % r_)
        return r_

    def follow(s, t):
        """
        The joints of the robot, 100 times a second.
        """
        if t >= s.next:
            s("step", t, S._mj_data.qpos.copy())
            s.next = t + 0.01 - 1e-6

    def fill(s, rgb, depth, X, mask):
        a, z, cloth = s("picture")
        both = cloth & ~mask
        if (
            both.sum() > 500
        ):  # the colour of the T-shirt is taken from where the camera sees it
            g_ = np.median(rgb[both], axis=0) / np.maximum(
                np.median(a[both], axis=0), 1
            )
            s.gain = (
                g_
                if not s.kept
                else s.gain * 0.8 + 0.2 * g_
                if state["phase"] == 0
                and abs(g_ / g_.sum() - s.gain / s.gain.sum()).max() < 0.05
                else s.gain
            )
        b = a.astype(np.float32)
        b[cloth] *= s.gain
        b = np.clip(b, 0, 255).astype(np.uint8)
        o, oz = rgb.copy(), depth.copy()
        o[mask] = b[mask]
        oz[mask] = z[mask]
        s.kept.append(None)
        return o, oz

    def correct(s, o, X, mask):
        """
        Shows the twin the edge of the T-shirt, where the camera itself sees it.
        """
        if o["edges"] is None:
            return
        q = np.asarray(o["edges"].outline)
        c = (q - X[:3, 3]) @ X[:3, :3]
        uv = np.rint(c[:, :2] / c[:, 2:] * FOCAL + [CW / 2, CH / 2]).astype(int)
        near = cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(
            bool
        )
        ok = (
            (uv[:, 0] >= 6)
            & (uv[:, 1] >= 6)
            & (uv[:, 0] < CW - 6)
            & (uv[:, 1] < CH - 6)
        )
        ok[ok] &= ~near[uv[ok, 1], uv[ok, 0]]
        ok &= (q[:, 2] < TOP + 0.04) & (q[:, 0] < -0.012)
        return s("correct", q[ok][:, :2][:: max(1, ok.sum() // 250)])


twin = None
trace = []


def lay_out_twin(l, r):
    if twin:
        print(
            "  twin laid out,",
            twin(
                "place",
                S._mj_data.time,
                S._mj_data.qpos.copy(),
                {"LEFT_HEM": np.array(l[:2]), "RIGHT_HEM": np.array(r[:2])},
            ),
            flush=True,
        )
        twin.placed = True


def picture():
    f = S.capture_rgbd(camera_name=mount.name, height=CH, width=CW).result
    X = world.compute_forward_kinematics_np(root=world.root, tip=camera.root)
    X = X.copy()
    X[:2, 3] += HEAD_OFF
    rgb, z, t = np.ascontiguousarray(f.color), np.asarray(f.depth), S._mj_data.time
    if not FILL:
        return eyes.look(rgb, z, X, t)
    if state.get("of") is not S._mj_model:
        state["of"] = m = S._mj_model
        m.vis.global_.offwidth, m.vis.global_.offheight = (
            max(CW, m.vis.global_.offwidth),
            max(CH, m.vis.global_.offheight),
        )
        state["mask"] = RobotMask(
            m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, mount.name), CW, CH
        )
    began = time.perf_counter()
    hidden = state["mask"](S._mj_data)
    a, b, left = memory.fill(rgb, z, X, hidden, t, state.get("believable", 1e9))
    by_memory = (a, b)
    a, b = twin.fill(rgb, z, X, hidden) if twin and twin.placed else (a, b)
    took = time.perf_counter() - began
    state.setdefault("filling", []).append(took)
    o = eyes.look(np.ascontiguousarray(a), np.asarray(b, np.float32), X, t)
    o["took"] += took
    o["depth"] = (
        b if twin and twin.placed and state["doing"].startswith("1") else z
    )  # in the second fold only what the camera itself sees moves the goals
    if twin and twin.placed:
        fix = twin.correct(o, X, hidden)
        spent = sum(eyes.times.values())
        raw = eyes.look(rgb, z, X, t)["keypoints"]
        mem = eyes.look(
            np.ascontiguousarray(by_memory[0]),
            np.asarray(by_memory[1], np.float32),
            X,
            t,
        )["keypoints"]
        trace.append(
            dict(
                t=t,
                X=X,
                raw=raw,
                memory=mem,
                twin=o["keypoints"],
                truth={l.name: engine.positions[v].copy() for l, v in VERTEX.items()},
                twin_landmarks=twin("landmarks"),
                fix=fix,
                rgb=cv2.imencode(".jpg", rgb[..., ::-1], [1, 93])[1],
                filled=cv2.imencode(".jpg", a[..., ::-1], [1, 93])[1],
                mask=cv2.imencode(".png", hidden.astype(np.uint8))[1],
                stage=state["doing"],
                phase=state["phase"],
            )
        )
    small = cv2.resize(rgb, (224, 168), interpolation=cv2.INTER_AREA)
    im = o["image"]
    im[6:174, 6:230] = small
    cv2.rectangle(im, (6, 6), (230, 174), (255, 255, 255), 1)
    cv2.putText(im, "camera", (12, 168), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return o


# where to look from: the posture closest to the way of the hand from which the camera sees the whole T-shirt past the arm
views = Views(S._mj_model, S._mj_data, "head_rgbd_sensor_link", TOP)
APPROACH = {
    "arm_lift_joint": 0.64,
    "arm_flex_joint": -1.5,
    "arm_roll_joint": 0.06,
    "wrist_flex_joint": -1.1,
    "wrist_roll_joint": -0.1,
}
SWUNG = [{}] + [
    dict(arm_flex_joint=f, arm_roll_joint=r, wrist_flex_joint=w)
    for f in (-0.9, -1.3, -1.7, -2.1)
    for r in (-0.8, -0.4, 0, 0.4, 0.8)
    for w in (-1.2, -0.3)
]


def reaching(grasp):
    return {
        BASE[0]: float(grasp[0]) + 0.58,
        BASE[1]: float(grasp[1]) + 0.08,
        BASE[2]: math.pi,
        **APPROACH,
    }  # how the robot stands with its hand above that point


def go_and_look(name, points, following, enough, fallbacks=2):
    """
    Turns to where it sees the points, everything moving at once, and looks; elsewhere
    again if that does not show enough.
    """
    start = views.read(S._mj_data)
    start.update({h: start[h] for h in HEAD_JOINTS})
    choices = []
    for x in ((0, 0.08, 0.16, 0.24), (0.16, 0.24, 0.32), (0.24, 0.32, 0.40))[
        : 1 + fallbacks
    ]:
        v = views.nearest(
            start,
            {**following, **{h: start[h] for h in HEAD_JOINTS}},
            points,
            SWUNG,
            x,
            (-0.3, -0.15, 0, 0.15, 0.3),
            (-0.5, -0.25, 0, 0.25, 0.5),
        )
        v and choices.append(v)
    for i, (t, q, how) in enumerate(choices):
        t0 = S._mj_data.time
        video.text = "turns to look: " + name
        run(
            Parallel(
                nodes=[
                    NavigateAction(planar_goal_pose=pose(*(q[b] for b in BASE))),
                    joints({j: q[j] for j in ARM_JOINTS}, 0.12),
                    joints({j: q[j] for j in HEAD_JOINTS}, 0.03),
                ]
            )
        )
        print(
            "  %s: in place after %.1f s (%.1f planned with the way on), %s"
            % (name, S._mj_data.time - t0, t, how),
            flush=True,
        )
        if eyes is None:
            return None
        o = look(name if i == 0 else f"{name} again {i}")
        if o["keypoints"] and enough(o):
            return o
        print("not seen well enough, looks again", flush=True)
    return None


from coraplex.robot_plans.actions.composite.folding import FoldPath
from krrood_spatial_math.spatial_types import RotationMatrix
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

FORCE = float(os.environ.get("FORCE", 10.0))
SLIDING = float(os.environ.get("SLIDING", 0.25))
TILT = float(os.environ.get("TILT", 1.1))
WIDTH = float(os.environ.get("WIDTH", 0.05))
LEAD = 0.15
LEG = (0.0, 1.16)
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose


@dataclass(eq=False, repr=False, kw_only=True)
class SlideCloth(FoldStageAction):
    """
    Presses the fingertips onto the cloth and slides it over the table, holding the
    pressing force as measured at the wrist.
    """

    plan: dict = field(default_factory=dict)

    def create_steps(self):
        self._paths = [self._variable_path(name="slide")]
        [p] = self._paths
        go = lambda pose, v: self.tool_center_point_goal(
            target=pose, arm=self.arm, cruise_linear_velocity=v
        )
        first = self._move_fingers_at(target=p.approach, state_type=GripperState.OPEN)
        first.nodes[0].width = WIDTH
        first.nodes[1].position_threshold = 0.03
        steps = [first, go(p.pinch, 0.10), go(p.release, SLIDING), go(p.retreat, 0.3)]
        steps[1].position_threshold = 0.0004
        steps[2].position_threshold = 0.025

        # the base stays clear of the desk's leg and turns a little instead of following the hand all the way
        def base(x, y):
            at = [x + 0.60, min(y + 0.08, LEG[1] - 0.27)]
            yaw = math.pi - math.asin(np.clip((y + 0.08 - at[1]) / 0.62, -0.6, 0.6))
            return CartesianPose(
                kinematic_chain=KinematicChain(root=world.root, tip=self.robot.root),
                goal_pose=Pose3Dimensional.from_xyz_rpy(
                    x=float(at[0]),
                    y=float(at[1]),
                    z=float(self.robot.root.global_pose.position.z),
                    yaw=yaw,
                    reference_frame=world.root,
                ),
                weight=0.5,
                position_threshold=0.3,
                orientation_threshold=0.5,
                cruise_linear_velocity=0.2,
            )

        steps[0].add_node(node=base(*self.plan["start"]))
        steps[2].add_node(node=base(*self.plan["end"]))
        return steps

    def hand(self, q):
        return self.arm.end_effector.tool_frame_goal_for_grasp(
            grasp_pose=Pose3Dimensional(
                position=P(*map(float, q), reference_frame=world.root),
                orientation=RotationMatrix.from_rpy(
                    pitch=TILT, yaw=math.pi, reference_frame=world.root
                ).quaternion,
                reference_frame=world.root,
            )
        )

    def _path_of(self, *, move):
        a, b = (np.array([*self.plan[k], TOP]) for k in ("start", "end"))
        up = np.array([0, 0, 1.0])
        return FoldPath(
            approach=self.hand(a + up * 0.10),
            pinch=self.hand(a + up * 0.012),
            carry=[self.hand(b)] * (self.motion.waypoint_count + 1),
            release=self.hand(b + up * 0.02),
            retreat=self.hand(b + up * 0.10),
        )

    def grasp_point(self):
        X = world.compute_forward_kinematics_np(
            root=world.root, tip=self.arm.end_effector.tool_frame
        )
        return X[:3, :3] @ GRASP + X[:3, 3]

    def regulate(self, t):
        """
        Runs at 40 Hz like the controller: stops lowering at the wanted force, then
        leads the hand to the corner and corrects its height by the force.
        """
        if t < getattr(self, "due", 0) or not self.nodes:
            return
        self.due = t + 0.025
        lower, slide = self.nodes[1], self.nodes[2]
        running = lambda n: n.life_cycle_state == LifeCycleValue.RUNNING
        [p] = self._paths
        if not (running(lower) or running(slide)):
            return
        q = self.grasp_point()
        force = (
            sum(engine.pressing_force(body_name=b)[2] for b in HAND)
            if engine is not None
            else FORCE * (q[2] < TOP + 0.045)
        )
        self.forces = getattr(self, "forces", [])
        self.forces.append(
            (
                round(t, 3),
                round(float(force), 2),
                round(100 * (q[2] - TOP), 2),
                round(float(q[0]), 3),
                round(float(q[1]), 3),
            )
        )
        self.felt = 0.5 * getattr(self, "felt", 0.0) + 0.5 * force
        error = math.log(
            max(self.felt, 0.3) / FORCE
        )  # pressed cloth stiffens so fast that the height goes with the logarithm of the force
        if running(lower):
            if self.felt < 0.5 and not hasattr(self, "steady"):
                return  # still on the way down
            self.steady = getattr(self, "steady", 0) + 1 if abs(error) < 0.6 else 0
            dz = float(np.clip(0.0015 * error, -0.005, 0.003))
            dz = dz if abs(dz) > 0.0006 else math.copysign(0.0006, dz)
            if self.steady >= 4:
                self.set_variable_pose(variable_pose=p.pinch, value=self.hand(q))
                print(
                    "t=%.1f presses with %.1f N, fingers %.1f cm above the table"
                    % (t, self.felt, 100 * (q[2] - TOP)),
                    flush=True,
                )
            else:
                self.set_variable_pose(
                    variable_pose=p.pinch,
                    value=self.hand([*self.plan["start"], q[2] + dz]),
                )
        else:
            self.way_of_hand = [*getattr(self, "way_of_hand", []), (t, q[:2].copy())]
            self.height = q[2] + float(np.clip(0.012 * error, -0.04, 0.02))
            end = np.array(self.plan["end"])
            way = end - q[:2]
            left = np.linalg.norm(way)
            xy = end if left < LEAD else q[:2] + way / left * LEAD
            self.track = [*getattr(self, "track", []), q[:2]]
            stalled = (
                len(self.track) > 30
                and np.linalg.norm(self.track[-1] - self.track[-12]) < 0.004
            )
            if stalled and left < 0.06:
                self.set_variable_pose(variable_pose=p.release, value=self.hand(q))
                print(
                    "t=%.1f the arm reaches no farther, %.1f cm short"
                    % (t, 100 * left),
                    flush=True,
                )
                return
            self.set_variable_pose(
                variable_pose=p.release, value=self.hand([*xy, self.height])
            )

    def result(self, t, taken, o):
        """
        Leads the hand on by as much as the packet is still away from the corner.
        """
        if o["edges"] is None or not getattr(self, "way_of_hand", None):
            return
        low, high = extent(o)
        size = high - low
        if abs(size[0] - PACKET["size"][0]) > 0.05:
            return  # the arm hides the side towards it, which does not matter, but not the two that belong into the corner
        way = np.array([CORNER_XY[0] - low[0], CORNER_XY[1] - high[1]])
        hand = min(self.way_of_hand, key=lambda x: abs(x[0] - taken))[1]
        end = hand + way
        end[1] = min(end[1], self.reach)
        jump = np.linalg.norm(end - self.plan["end"])
        before = getattr(self, "doubted", None)
        self.doubted = end
        if jump > 0.04 and (before is None or np.linalg.norm(before - end) > 0.02):
            return  # one odd picture does not lead the hand astray
        self.corrections = [
            *getattr(self, "corrections", []),
            (
                round(t, 2),
                round(100 * float(np.linalg.norm(end - self.plan["end"])), 1),
                round(100 * float(np.linalg.norm(way)), 1),
            ),
        ]
        self.plan["end"] = end


def slide(text, start, end):
    video.text = text
    act = SlideCloth(
        t_shirt=shirt,
        arm=arm,
        stage=FoldStage(
            moves=(
                FoldMove(
                    grasped=GarmentPoint.from_landmark(landmark=LM.LEFT_HEM),
                    placement=OntoPoint(
                        point=GarmentPoint.from_landmark(landmark=LM.RIGHT_HEM)
                    ),
                ),
            )
        ),
        motion=FoldingMotion(waypoint_count=1),
        plan=dict(start=start, end=end),
        orientation_threshold=0.15,
    )
    print(
        text,
        "from",
        np.round(start, 3).tolist(),
        "to",
        np.round(end, 3).tolist(),
        flush=True,
    )
    state["each_step"] = [act.regulate]
    act.reach = CORNER_XY[1] - 0.03
    state["slide"] = act
    m_ = (np.array(start) + 2 * np.array(end)) / 3
    try:
        run(
            Parallel(
                nodes=[
                    act,
                    LookAtWhileDrivingAction(
                        look_target=Pose3Dimensional.from_xyz_rpy(
                            x=float(m_[0]),
                            y=float(m_[1]),
                            z=TOP,
                            reference_frame=world.root,
                        )
                    ),
                ]
            )
        )  # the head keeps the packet in view
    except Exception as x:
        d, mm = S._mj_data, S._mj_model
        nm = lambda g_: mujoco.mj_id2name(
            mm, mujoco.mjtObj.mjOBJ_BODY, mm.geom_bodyid[g_]
        )
        print(
            "STUCK",
            type(x).__name__,
            {n: round(v, 2) for n, v in views.read(d).items()},
            {
                tuple(sorted((nm(c.geom1), nm(c.geom2))))
                for c in d.contact[: d.ncon]
                if c.dist < 0
            },
            flush=True,
        )
        raise
    finally:
        state["slide"] = None
        print(
            "  packet: (t, goal moved by cm, still to go cm)",
            getattr(act, "corrections", []),
            flush=True,
        )
        state["each_step"] = []
        np.save(OUT / "forces.npy", np.array(getattr(act, "forces", [])))
    f = np.array(act.forces)
    np.save(OUT / "forces.npy", f)
    print(
        "done, t=%.1f, pressed with %.1f N on average, %.1f to %.1f N"
        % (
            S._mj_data.time,
            *(
                g(f[f[:, 1] > 0.5][:, 1]) if (f[:, 1] > 0.5).any() else 0
                for g in (np.mean, np.min, np.max)
            ),
        ),
        flush=True,
    )
    measure(text)


def pose(x, y, yaw):
    return Pose2Dimensional.from_xy_yaw(
        x=float(x), y=float(y), yaw=float(yaw), reference_frame=world.root
    )


def measure(name):
    if engine is None:
        return
    w = engine.positions
    (_, (a, b), _) = cv2.minAreaRect(w[:, :2].astype(np.float32))
    L = {l: w[i] for l, i in VERTEX.items()}
    d = lambda p, q: round(100 * float(np.linalg.norm(p[:2] - q[:2])), 1)
    r = dict(
        name=name,
        t=round(S._mj_data.time, 1),
        outline_cm=sorted([round(100 * a, 1), round(100 * b, 1)], reverse=True),
        height_cm=round(100 * float(np.percentile(w[:, 2], 99) - TOP), 1),
        collar_to_hem_cm=d(
            (L[LM.LEFT_COLLAR] + L[LM.RIGHT_COLLAR]) / 2,
            (L[LM.LEFT_HEM] + L[LM.RIGHT_HEM]) / 2,
        ),
        middle=np.round((w.min(0) + w.max(0))[:2] / 2, 3).tolist(),
        bounds=[np.round(f(w[:, :2], axis=0), 3).tolist() for f in (np.min, np.max)],
        hem_corners_cm=d(L[LM.LEFT_HEM], L[LM.RIGHT_HEM]),
        shoulders_cm=d(L[LM.LEFT_SHOULDER], L[LM.RIGHT_SHOULDER]),
    )
    print(r, flush=True)
    log["folds"].append(r)
    np.save(OUT / f"cloth_{len(log['folds'])}.npy", w)
    (OUT / "log.json").write_text(json.dumps(log, indent=1))


def hem_corners_flat(k, edges, neck):
    """
    Both hem corners of the shirt lying flat: keypoints put onto the seen outline.

    A corner without a keypoint, as when a sleeve hangs down the table, is the end of a
    seen edge that is as far from the neck as the other corner and farthest from that
    one.
    """
    outline = edges.outline[:, :2]
    ends = [p.to_np()[:2] for e in edges.edges for p in (e.start, e.end)]
    snap = lambda p: (
        min(ends, key=lambda q: np.linalg.norm(q - p))
        if min(np.linalg.norm(q - p) for q in ends) < 0.05
        else outline[np.linalg.norm(outline - p, axis=1).argmin()]
    )
    c = [
        snap(np.array(k[n][:2]))
        for n in ("waist_left", "waist_right")
        if k.get(n, (0, 0, 0, 0))[3] >= 0.4
    ]
    if not c:
        raise SystemExit("no hem corner seen")
    if len(c) == 1:
        u = c[0] - neck
        u = (
            np.array([0.0, np.sign(u[1])])
            if abs(u[1]) > abs(u[0])
            else np.array([np.sign(u[0]), 0.0])
        )
        q = [p for p in ends if abs((p - c[0]) @ u) < 0.08]
        c.append(max(q, key=lambda p: np.linalg.norm(p - c[0])))
        print("one hem corner taken from the seen edges", c[1].round(3), flush=True)
    return c


ARM = 0.078
MOTION = FoldingMotion(
    **json.loads(
        os.environ.get(
            "MOTION",
            '{"carrying_velocity":0.2,"pinch_height":0.022,"waypoint_tolerance":0.03}',
        )
    )
)
two_fold = TwoFoldAction(t_shirt=shirt, arm=arm, motion=MOTION)


@dataclass(eq=False, repr=False, kw_only=True)
class HandKnows(TickCounter):
    """
    Done as soon as the hand camera has told where the cloth lies, or after 3 s.
    """

    def _reached_target(self):
        t = S._mj_data.time
        state["asked"] = state.get("asked") or t
        return state["guide"].knows() or t - state["asked"] > 3


class LiesStill(TickCounter):
    """
    Waits above a T-shirt that is still moving.
    """

    def _reached_target(self):
        return state["live"].lies_still()


@dataclass(eq=False, repr=False, kw_only=True)
class Stage(FoldStageAction):
    """
    A stage of the declared action that gives the fingers time to meet before it lifts
    the cloth.
    """

    def _steps_along(self, *, path):
        steps = super()._steps_along(path=path)
        state.get("live") and steps[0].add_node(node=LiesStill())
        state.get("guide") and steps[0].add_node(node=HandKnows())
        if self.edgewise:
            steps[
                -3
            ].position_threshold = (
                0.02  # the desk keeps the base off, so the last bit takes the arm long
            )
        if FRICTION:
            steps[0].nodes[0].width = (
                OPEN2 if self.stage == TwoFoldAction.stages[1] else OPEN
            )
            steps[-2].nodes[0].width = LET_GO
            steps[2] = Parallel(
                nodes=[
                    self._closing_goal(path),
                    CountSimulationTimeSeconds(
                        seconds=float(os.environ.get("CLOSING", 1.6))
                    ),
                ]
            )  # the motor closes by force, see `motor`
        else:
            steps[2].add_node(
                node=CountSimulationTimeSeconds(
                    seconds=float(os.environ.get("CLOSING", 1.3))
                )
            )
        return steps

    shift = np.zeros(2)
    """
    How far the hand camera sees the cloth from where the head camera saw it.
    """

    def closing_started(self):
        return self.nodes[2].life_cycle_state != LifeCycleValue.NOT_STARTED

    @property
    def edgewise(self):
        return EDGE1 and self.stage == TwoFoldAction.stages[0]

    def _closing_goal(self, path):
        g = self.tool_center_point_goal(target=path.pinch, arm=self.arm)
        g.position_threshold = 0.02
        return g

    def _path_of(self, *, move):
        """
        On a smooth table the half circle, which keeps the cloth taut, drags the shirt
        along.

        Here the cloth hangs from the hand like a chain whose sideways pull, its weight
        over the length `PULL`, stays below what friction holds; the second half of the
        way mirrors the first
        """
        live = getattr(self, "live_points", None)
        at = (
            lambda point: np.array(
                [*np.mean([live[l] for l in point.landmarks], axis=0), TOP]
            )
        )  # changing the world's landmarks under way would make the controller start over
        g, t = (
            (at(move.grasped), at(move.placement.point))
            if live
            else (
                move.grasped.world_position(t_shirt=self.t_shirt).to_np()[:3],
                move.target(t_shirt=self.t_shirt).to_np()[:3],
            )
        )
        g = np.array([0.0, g[1], g[2]]) if self.edgewise else g
        g, t = g + [*self.shift, 0.0], t + [*self.shift, 0.0]
        if self.stage == TwoFoldAction.stages[0] and not self.edgewise:
            g[0] = min(g[0], 0.0)  # past the desk's edge nothing lies under the fingers
        way = t - g
        whole = np.linalg.norm(way[:2])
        way = way / whole
        whole += (
            FARTHER
            if FRICTION and self.stage == TwoFoldAction.stages[1]
            else FARTHER1
            if self.edgewise
            else 0.0
        )
        half = whole / 2
        low = self.motion.pinch_height
        a = PULL
        thick = (
            (THICK if self.stage == TwoFoldAction.stages[1] else THICK1)
            if FRICTION
            else 0.0
        )
        if not hasattr(self, "facing"):
            self.facing = RotationMatrix.from_rpy(
                pitch=self.motion.pinch_pitch, yaw=math.pi, reference_frame=world.root
            ).quaternion
        hand = lambda along, height: self.arm.end_effector.tool_frame_goal_for_grasp(
            grasp_pose=Pose3Dimensional(
                position=P(
                    *map(float, g + way * along + [0, 0, height]),
                    reference_frame=world.root,
                ),
                orientation=self.facing,
                reference_frame=world.root,
            )
        )
        if self.edgewise:
            """
            The hand comes level to the desk's edge, one finger below the hanging hem
            and one above, and turns down while it carries.
            """

            def level(along, height, share):
                return self.arm.end_effector.tool_frame_goal_for_grasp(
                    grasp_pose=Pose3Dimensional(
                        position=P(
                            *map(float, g + way * along + [0, 0, height]),
                            reference_frame=world.root,
                        ),
                        orientation=RotationMatrix.from_rpy(
                            roll=ROLL1,
                            pitch=PITCH1 + (LAND1 - PITCH1) * min(1.0, max(0.0, share)),
                            yaw=math.pi,
                            reference_frame=world.root,
                        ).quaternion,
                        reference_frame=world.root,
                    )
                )

            v = lambda u: whole * u
            rise = RISE1
            n = self.motion.waypoint_count
            arc = [
                (whole * (1 - math.cos(math.pi * u)) / 2, rise * math.sin(math.pi * u))
                for u in np.linspace(0, 1, n + 1)[1:]
            ]
            carry = [level(-EDGE_X, 0.06, 0.0)] + [
                level(
                    x - EDGE_X * (1 - x / whole),
                    max(h, 0.06 * (1 - x / whole)) + (low + THICK1) * (x / whole),
                    x / whole / 0.7,
                )
                for x, h in arc
            ]
            return FoldPath(
                approach=level(-EDGE_X - 0.09, EDGE_Z, 0.0),
                pinch=level(-EDGE_X, EDGE_Z, 0.0),
                carry=carry,
                release=level(whole, low + max(THICK1, DROP), 1.0),
                retreat=level(whole, self.motion.approach_height, 1.0),
            )
        up = [
            (s - a * math.asinh(s / a), math.hypot(s, a) - a + low)
            for s in np.linspace(0.25, 1, (self.motion.waypoint_count) // 2) * half
        ]
        down = [
            (
                whole - (v - LAY * math.asinh(v / max(LAY, 1e-6))),
                math.hypot(v, LAY) - LAY - SHORTER + low,
            )
            for v in np.linspace(1, 0.25, self.motion.waypoint_count // 2) * half
        ]
        over = [*up, (half, (up[-1][1] + down[0][1]) / 2), *down]
        over = [(v, low + (h - low) * RISE2) for v, h in over]
        high = self.motion.approach_height
        return FoldPath(
            approach=hand(0, high),
            pinch=hand(0, getattr(self, "low_now", low)),
            carry=[hand(v, h + thick * min(1.0, 2.5 * v / whole)) for v, h in over],
            release=hand(whole, low + (max(thick, DROP) if FRICTION else 0)),
            retreat=hand(whole, high),
        )

    def keep_tips_above_table(self, t):
        """
        Lowers the hand and raises it again while the fingers close, as their tips swing
        down by more than a centimetre: they stay just above the table, where they
        gather the cloth without jamming.

        Runs at 40 Hz, from the robot's joints alone
        """
        if (
            self.edgewise
            or t < getattr(self, "due", 0)
            or not self.nodes
            or state["phase"]
            or self.nodes[0].life_cycle_state == LifeCycleValue.NOT_STARTED
        ):
            return
        self.due = t + 0.025
        m, d = S._mj_model, S._mj_data
        low = 1.0
        for g in TIP_GEOMS(m):
            q = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[q] : m.mesh_vertadr[q] + m.mesh_vertnum[q]]
            low = min(
                low, (v @ d.geom_xmat[g].reshape(3, 3)[2]).min() + d.geom_xpos[g][2]
            )
        X = world.compute_forward_kinematics_np(
            root=world.root, tip=self.arm.end_effector.tool_frame
        )
        grasp = (X[:3, :3] @ GRASP + X[:3, 3])[2]
        if (
            self.nodes[2].life_cycle_state == LifeCycleValue.RUNNING
            and engine is not None
            and min(squeeze()) < 4.0
        ):  # until the pleat is caught, the tips press lightly on the cloth, as felt at the wrist
            force = sum(engine.pressing_force(body_name=b)[2] for b in TIPS)
            self.lower = float(
                np.clip(
                    getattr(self, "lower", 0.0)
                    + (
                        0.0006
                        if force < PRESS[0]
                        else -0.0008
                        if force > PRESS[1]
                        else 0.0
                    ),
                    -0.004,
                    0.014,
                )
            )
            self.pressed = [
                *getattr(self, "pressed", []),
                (
                    round(t, 2),
                    round(float(force), 1),
                    round(1000 * self.lower, 1),
                    round(1000 * (low - TOP), 1),
                ),
            ]
        self.low_now = float(
            np.clip(grasp - low + CLEARANCE - getattr(self, "lower", 0.0), -0.01, 0.04)
        )
        [variable], [move] = self._paths, self.stage.moves
        self.set_variable_pose(
            variable_pose=variable.pinch, value=self._path_of(move=move).pinch
        )

    def work_out_again(self):
        """
        Takes the goals that are still ahead from where the landmarks lie now.
        """
        [variable], [move] = self._paths, self.stage.moves
        for v, p in zip(variable.poses, self._path_of(move=move).poses):
            self.set_variable_pose(variable_pose=v, value=p)


DROP = float(os.environ.get("DROP", 0.01))
LET_GO = float(
    os.environ.get("LET_GO", 0.045)
)  # lets go just above the table and opens no farther than the cloth needs, so the fingers do not sweep it aside
CLEARANCE = float(os.environ.get("CLEARANCE", 0.004))
TIP_GEOMS = lambda m: [
    g
    for g in range(m.ngeom)
    if m.geom_contype[g]
    and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) in TIPS
]
PRESS = json.loads(os.environ.get("PRESS", "[2,5]"))  # N
FARTHER = float(
    os.environ.get("FARTHER", 0.05)
)  # past the edge below, or the flap slides back off the thick middle
EDGE1 = "PLEAT1" not in os.environ
EDGE_X, EDGE_Z, RISE1 = (
    float(os.environ.get(n, v))
    for n, v in (("EDGE_X", 0.045), ("EDGE_Z", 0.0), ("RISE1", 0.16))
)
ROLL1, PITCH1, LAND1 = (
    math.radians(float(os.environ.get(n, v)))
    for n, v in (("ROLL1", 90), ("PITCH1", 0), ("LAND1", 60))
)
RISE2 = float(os.environ.get("RISE2", 0.7))
FARTHER1 = float(os.environ.get("FARTHER1", 0.03))
THICK1 = float(os.environ.get("THICK1", 0.025))
THICK = float(
    os.environ.get("THICK", 0.035)
)  # the second fold goes over a packet several centimetres thick
OPEN2 = float(
    os.environ.get("OPEN2", 0.035)
)  # wide enough that one finger comes down beside the packet
OPEN = float(
    os.environ.get("OPEN", 0.08)
)  # how wide the fingers stand before they gather the cloth
PULL = float(os.environ.get("PULL", 0.03))
LAY = float(os.environ.get("LAY", 0.0))
SHORTER = float(
    os.environ.get("SHORTER", 0.02)
)  # laying down, the hand stays right above where the cloth comes to lie, so it pulls nothing along; the fingers hold 2 cm of the length
import dataclasses as dataclasses_

PINCH2 = float(os.environ.get("PINCH2", 0.022))  # low enough to take every layer
TEXT = ("1. neck middle onto hem middle", "2. left hem corner onto the right one")
shirt_at = {}
DEEP = float(os.environ.get("DEEP", 0.017))
TIP = 0.021  # how much of the collar the fingertips take; how far they reach beyond where the fingers meet


def cloud(o):
    """:return: the points in the world the depth camera measured"""
    import perception
    from perception import FOCAL, W, H

    v, u = np.mgrid[0 : o["depth"].shape[0], 0 : o["depth"].shape[1]]
    z = perception.as_xtion(o["depth"], np.random.default_rng(1))
    z = np.nan_to_num(np.asarray(z, float))
    z = z / 1000 if z.max() > 50 else z
    X = o["world_T_camera"]
    return (
        np.stack([(u - W / 2) / FOCAL * z, (v - H / 2) / FOCAL * z, z], -1).reshape(
            -1, 3
        )
        @ X[:3, :3].T
        + X[:3, 3]
    )


def hang(o, y, wide=0.02):
    """:return: how far the collar hangs down the desk and stands off it at y, as the depth camera sees it"""
    q = cloud(o)
    q = q[
        (abs(q[:, 1] - y) < wide)
        & (q[:, 0] > 0.002)
        & (q[:, 0] < 0.10)
        & (q[:, 2] < TOP + 0.01)
        & (q[:, 2] > TOP - 0.12)
    ]
    return (
        (0.0, 0.0, len(q))
        if len(q) < 15
        else (
            float(TOP - np.percentile(q[:, 2], 3)),
            float(np.percentile(q[:, 0], 97)),
            len(q),
        )
    )


def aim_at_collar(o, y):
    """
    Sets how far from the desk's edge and how deep the fingers close, so they take
    `DEEP` of the collar, or has them gather a pleat where too little hangs down.
    """
    global EDGE1, EDGE_X, EDGE_Z
    if "EDGE_X" in os.environ or "PLEAT1" in os.environ:
        return
    down, off, n = hang(o, y)
    w = engine.positions
    w = w[(abs(w[:, 1] - y) < 0.02) & (w[:, 0] > 0)]
    true = (TOP - w[:, 2].min(), w[:, 0].max()) if len(w) else (0, 0)
    EDGE_Z = min(0.0, -(down - 0.034))
    reach = off + 0.28 * (down + EDGE_Z)
    EDGE_X = max(reach - DEEP + TIP, 0.025)
    EDGE1 = reach - (EDGE_X - TIP) > 0.007
    print(
        "collar hangs %.1f cm down and %.1f cm off the desk (%d points; in truth %.1f and %.1f): %s"
        % (
            100 * down,
            100 * off,
            n,
            100 * true[0],
            100 * true[1],
            "fingers meet %.1f cm in front of the edge, %.1f cm deep"
            % (100 * EDGE_X, -100 * EDGE_Z)
            if EDGE1
            else "too little, gathers a pleat",
        ),
        flush=True,
    )


def landmarks(points):
    shirt_at.update({l: np.array(p[:2], float) for l, p in points.items()})
    return put_landmarks(points)


def put_landmarks(points):
    """
    What RoboKudo saw, on the tabletop where cloth hangs below it, as in the first demo.
    """
    with world.modify_world():
        shirt.update_landmark_positions(
            landmark_positions=[
                TShirtLandmarkPosition(
                    landmark=l,
                    position=P(
                        float(p[0]), float(p[1]), TOP, reference_frame=world.root
                    ),
                )
                for l, p in points.items()
            ]
        )


def tell_what_hand_camera_saw(guide, st):
    n = [x for x in guide.log if x[1] is not None]
    print(
        "  hand camera: %d pictures, %d told where the cloth lies, %.0f ms each, shift used %s mm"
        % (
            len(guide.log),
            len(n),
            1000 * np.median([x[2] for x in guide.log] or [0]),
            (1000 * st.shift).round(1).tolist(),
        ),
        flush=True,
    )
    log.setdefault("guide", []).append(guide.log)


def stage(k, looked=None, points=None):
    """
    Makes stage `k` of the declared action.
    """
    video.text = TEXT[k]
    [st] = [x for x in two_fold.create_steps() if x.stage == TwoFoldAction.stages[k]]
    st = Stage(
        t_shirt=st.t_shirt,
        arm=st.arm,
        motion=dataclasses_.replace(MOTION, pinch_height=PINCH2) if k else MOTION,
        stage=st.stage,
        orientation_threshold=0.1,
    )
    m = st.stage.moves[0]
    print(
        TEXT[k],
        "from",
        m.grasped.world_position(t_shirt=shirt).to_np()[:3].round(3),
        "to",
        m.target(t_shirt=shirt).to_np()[:3].round(3),
        flush=True,
    )
    state.update(stage=st, phase=0, believable=1e9 if k == 0 else 2.0)
    live = Live(st, looked, points, k) if LOOKS_ALWAYS and looked else None
    state["live"] = live
    guide = None
    if HAND_CAMERA and looked and looked["edges"] is not None:
        video.text = TEXT[k] + ", led by the hand camera"
        guide = HandGuide(
            hand_eye, st, looked["edges"], lambda p: setattr(video, "seen", p)
        )
    state.update(guide=guide, asked=None)
    state["each_step"] = [
        Tug(k),
        GraspCheck(st, k),
        *([guide] if guide else []),
        *([st.keep_tips_above_table] if FRICTION else []),
        *([live] if live else []),
    ]
    middle = (
        m.grasped.world_position(t_shirt=shirt).to_np()[:3]
        + 2 * m.target(t_shirt=shirt).to_np()[:3]
    ) / 3
    if live:
        run(
            Parallel(
                nodes=[
                    st,
                    LookAtWhileDrivingAction(
                        look_target=Pose3Dimensional.from_xyz_rpy(
                            x=float(middle[0]),
                            y=float(middle[1]),
                            z=TOP,
                            reference_frame=world.root,
                        )
                    ),
                ]
            )
        )
    else:
        try:
            run(st)
        finally:
            guide and tell_what_hand_camera_saw(guide, st)
    state["each_step"] = []
    state["stage"] = state["guide"] = None
    if live:
        landmarks({l: np.array([*p, TOP]) for l, p in live.points.items()})
        print(
            "  live: %d results, %d without the T-shirt, corrections in cm"
            % (len(live.log), sum(x[1] is None for x in live.log)),
            [(a_, float(b_)) for a_, b_ in live.log if b_],
            flush=True,
        )
        print(
            "  filter:",
            live.tracker.counts,
            "goals moved in",
            getattr(live, "updates", 0),
            "control steps",
            flush=True,
        )
        log.setdefault("live", []).append(live.log)
        log.setdefault("tracked", []).append(
            [
                (
                    a_,
                    {str(l.name): q.tolist() for l, q in n_.items()},
                    {str(l.name): q.tolist() for l, q in p_.items()},
                    {str(l.name): w for l, w in h_.items()},
                )
                for a_, n_, p_, h_ in getattr(live, "seen_", [])
            ]
        )
    print("done, t=%.1f" % S._mj_data.time, flush=True)
    measure(TEXT[k])


from follow import Follower, corner_moved, in_view
from tracker import KeypointTracker
from fill import RobotMask, TableMemory
from hand_guide import HandCamera, HandGuide
from perception import FOCAL

FILL = LOOKS_ALWAYS and "RAW" not in os.environ
FOLLOWS_PACKET = os.environ.get("FOLLOWS_PACKET", "before")
memory = TableMemory(TOP, FOCAL, CW, CH)
GOAL_SPEED = (
    0.15  # m/s by which goals follow the keypoints, so Giskard never sees one jump
)
from types import SimpleNamespace
from coraplex.robot_plans.actions.core.navigation import LookAtWhileDrivingAction

hand_eye = HAND_CAMERA and HandCamera(
    world,
    hand_camera,
    lambda: np.ascontiguousarray(
        S.capture_rgb(camera_name=hand_mount.name, height=480, width=640).result
    ),
)


class GraspCheck:
    """
    Compares where the fingers begin to close with where the cloth really is.
    """

    def __init__(s, st, k):
        s.st, s.k, s.done = st, k, False

    def __call__(s, t):
        if s.done or not s.st.nodes or not s.st.closing_started():
            return
        s.done = True
        X = world.compute_forward_kinematics_np(
            root=world.root, tip=arm.end_effector.tool_frame
        )
        hand = (X[:3, :3] @ GRASP + X[:3, 3])[:2]
        w = engine.positions
        if s.k == 0:
            y = (w[VERTEX[LM.LEFT_COLLAR]] + w[VERTEX[LM.RIGHT_COLLAR]])[1] / 2
            rim = w[(abs(w[:, 1] - y) < 0.02), 0].max()
            off = dict(neck_middle=hand[1] - y, rim=hand[0] - rim)
        else:
            side_ = w[abs(w[:, 0] - hand[0]) < 0.005, 1].min()
            hem = min(w[VERTEX[LM.LEFT_HEM]][0], w[VERTEX[LM.RIGHT_HEM]][0])
            off = dict(side=hand[1] - side_, above_hem=hand[0] - hem)
        off = {n: round(1000 * float(v), 1) for n, v in off.items()}
        print(
            "  grasp t=%.2f: hand relative to the cloth, mm: %s" % (t, off), flush=True
        )
        log.setdefault("grasps", []).append(off)


def hem_from_side(l, r, edges):
    """:return: both hem corners, told from one side of the shirt as the arm hides the rest of the hem: the side meets the hem at a corner, at a right angle"""
    along = (r - l) / np.linalg.norm(r - l)
    side = np.array([-along[1], along[0]])
    side *= np.sign(side[0])
    best = None
    for a_, b_ in edges:
        for p, q in ((a_, b_), (b_, a_)):
            n = np.linalg.norm(q - p)
            u = (q - p) / max(n, 1e-6)
            if n < 0.10 or u @ side < 0.9:
                continue
            t = np.array([-u[1], u[0]])
            t *= np.sign(t @ along)
            for corner, k in ((l, 1), (r, -1)):
                off = np.linalg.norm(p - corner)
                if off < 0.10 and (best is None or off - 0.2 * n < best[0]):
                    best = (
                        off - 0.2 * n,
                        {
                            LM.LEFT_HEM: p if k > 0 else p - t * width,
                            LM.RIGHT_HEM: p if k < 0 else p + t * width,
                        },
                    )
    return best and best[1]


class Live:
    """
    RoboKudo keeps looking while the hand is on its way; the landmarks, and with them
    the goals still ahead, follow the T-shirt.
    """

    def __init__(s, st, looked, points, k):
        s.st, s.k, s.points = (
            st,
            k,
            {l: np.array(p[:2], float) for l, p in points.items()},
        )
        s.start = {l: p.copy() for l, p in s.points.items()}
        s.follower = Follower(looked)
        s.tracker = KeypointTracker(
            together=((LM.LEFT_HEM, LM.RIGHT_HEM), (LM.LEFT_COLLAR, LM.RIGHT_COLLAR))
            if k == 0
            else ((LM.LEFT_HEM, LM.RIGHT_HEM),)
        )
        s.tracker.start(s.points, S._mj_data.time)
        s.goals = {l: p.copy() for l, p in s.points.items()}
        s.log = []
        s.moves = []
        s.along = s.start[LM.RIGHT_HEM] - s.start[LM.LEFT_HEM]
        s.along /= np.linalg.norm(s.along)

    def running(s, i):
        return s.st.nodes[i].life_cycle_state == LifeCycleValue.RUNNING

    def seen(s, o):
        """
        Where the landmarks that may still change lie now, as far as the picture tells.
        """
        grasped = {LM.LEFT_COLLAR, LM.RIGHT_COLLAR} if s.k == 0 else {LM.LEFT_HEM}
        if state["phase"] == 0:
            if (
                s.k == 1
            ):  # of the packet, the pieces of its hem and its side that the arm leaves visible
                a, b = s.points[LM.LEFT_HEM], s.points[LM.RIGHT_HEM]
                along = (b - a) / np.linalg.norm(b - a)
                inward = np.array([-along[1], along[0]])
                inward *= np.sign(inward[0])
                up = inward * UPWARD
                m = (
                    corner_moved(
                        o, a - along * INSIDE - up, b + along * INSIDE - up, TOP
                    )
                    if o["edges"] is not None
                    else None
                )
                if m is None or m[0] is None:
                    return None
                s.follower.how = (
                    "edges",
                    *(None if x is None else round(100 * x, 1) for x in m[1]),
                )
                return {LM.LEFT_HEM: a + m[0], LM.RIGHT_HEM: b + m[0]}
            whole = WHOLE[s.k](
                o
            )  # everything in view: better than following from the first, distant look
            if (
                whole is not None
                and max(np.linalg.norm(whole[l][:2] - s.points[l]) for l in whole)
                < 0.15
            ):
                s.follower = Follower(o)
                s.start = {l: p[:2].copy() for l, p in whole.items()}
                s.follower.how = ("whole",)
            elif not s.follower.update(o):
                return None
            return {l: s.follower.moved(p) for l, p in s.start.items()}
        q = o["keypoints"]
        ends = (
            [p.to_np()[:2] for e in o["edges"].edges for p in (e.start, e.end)]
            if o["edges"] is not None
            else []
        )
        rest = [l for l in s.points if l not in grasped]
        if (
            s.k == 0
        ):  # the hem lies still or slides as a whole, its corners as far apart as before
            c = [
                np.array(v[:2])
                for n, v in q.items()
                if n.startswith("waist_") and v[3] >= 0.5
            ]
            nearest = lambda l: min(
                ((np.linalg.norm(p - s.points[l]), i) for i, p in enumerate(c)),
                default=(1.0, 0),
            )
            (dl, i), (dr, j) = nearest(LM.LEFT_HEM), nearest(LM.RIGHT_HEM)
            if (
                i != j
                and max(dl, dr) < 0.15
                and abs(np.linalg.norm(c[i] - c[j]) - width) < 0.03
            ):
                return {LM.LEFT_HEM: c[i], LM.RIGHT_HEM: c[j]}
            if o["edges"] is None:
                return None
            return hem_from_side(
                s.points[LM.LEFT_HEM],
                s.points[LM.RIGHT_HEM],
                [(e.start.to_np()[:2], e.end.to_np()[:2]) for e in o["edges"].edges],
            )
        if o["edges"] is None:
            return None
        p = s.points[LM.RIGHT_HEM]
        q = o["edges"].outline[:, :2] - p
        q = q[abs(q @ np.array([-s.along[1], s.along[0]])) < 0.02]
        off = (q @ s.along).max() - INSIDE if len(q) else 1.0
        return (
            {LM.RIGHT_HEM: p + s.along * off} if abs(off) < 0.08 else None
        )  # the side the cloth is laid onto

    def lies_still(s):
        """:return: whether the last two results, both recent, found the T-shirt in the same place"""
        t = S._mj_data.time
        s.asked = getattr(s, "asked", t)
        return (
            t - s.asked > 3
            or len(s.moves) > 1
            and t - s.moves[-2][0] < 1.0
            and np.linalg.norm(s.moves[-1][1] - s.moves[-2][1]) < 0.008
        )

    def hand_near_target(s, near):
        X = world.compute_forward_kinematics_np(
            root=world.root, tip=arm.end_effector.tool_frame
        )
        return (
            np.linalg.norm(
                (X[:3, :3] @ GRASP + X[:3, 3])[:2]
                - np.mean(
                    [
                        s.points[l]
                        for l in s.st.stage.moves[0].placement.point.landmarks
                    ],
                    axis=0,
                )
            )
            < near
        )

    def __call__(s, t):
        """
        At every step of the controller, leads the goals that are still ahead towards
        where the keypoints lie.
        """
        if (
            t < getattr(s, "due", 0)
            or not s.st.nodes
            or state["phase"] == 2
            or s.st.nodes[0].life_cycle_state == LifeCycleValue.NOT_STARTED
        ):
            return
        s.due = t + 0.025
        far = 0.0
        for l, p in s.points.items():
            way = p - s.goals[l]
            n = np.linalg.norm(way)
            far = max(far, n)
            if n > 1e-4:
                s.goals[l] = s.goals[l] + way * min(1.0, GOAL_SPEED * 0.025 / n)
        if far > 5e-4:
            s.st.live_points = s.goals
            s.st.work_out_again()
            s.updates = getattr(s, "updates", 0) + 1

    def result(s, t, taken, o):
        if (
            not s.st.nodes
            or state["phase"] == 2
            or state["phase"] == 1
            and s.hand_near_target(0.05)
        ):
            return
        if s.k == 1 and FOLLOWS_PACKET == "before" and not s.running(0):
            return  # from here on the packet moves only because the fingers touch it
        new = s.seen(o) if o["keypoints"] or s.k == 1 else None
        grasped = (LM.LEFT_COLLAR, LM.RIGHT_COLLAR) if s.k == 0 else (LM.LEFT_HEM,)
        if new and not (s.running(0) or s.running(1)):
            new = {
                l: p for l, p in new.items() if l not in grasped
            }  # the fingers have them already
        for q_ in (new or {}).values():
            q_[0] = min(
                q_[0], 0.0
            )  # cloth that hangs down is pinched at the desk's edge
        before = s.points
        what = s.tracker.update(
            new,
            taken,
            (lambda p: bool(in_view(np.array([[*p, TOP + 0.004]]), o)[0]))
            if s.k == 0
            else (lambda p: True),
        )
        s.points = s.tracker.points
        if any(w in ("taken", "moved") for w in what.values()):
            s.moves = [*s.moves, (taken, np.mean([s.points[l] for l in what], axis=0))]
        off = max(np.linalg.norm(s.points[l] - before[l]) for l in before)
        s.log.append((round(t, 2), round(100 * off, 1) if what else None))
        s.seen_ = [
            *getattr(s, "seen_", []),
            (
                taken,
                {l: np.array(p[:2]) for l, p in (new or {}).items()},
                s.points,
                what,
            ),
        ]
        if "moved" in what.values():
            print(
                "  live t=%.1f: a keypoint turned out to lie elsewhere, %.1f cm away"
                % (t, 100 * off),
                flush=True,
            )


class Shirt:
    """
    What RoboKudo knows about the T-shirt now; it looks again as soon as it has a
    result, whatever the robot does.
    """

    def __init__(s):
        s.pending = None
        s.reader = None
        s.seen = []
        s.known = None
        s.count = 0
        s.log = []

    def expect(s, reader, agree=0.02):
        s.reader, s.seen, s.known, s.agree = reader, [], None, agree

    def __call__(s, t):
        if s.pending is None:
            if not LOOKS_ALWAYS and s.reader is None:
                return  # between the looks before and after a fold, the head camera rests
            o = picture()
            s.pending = (t + o["took"], t, o)
            return
        due, taken, o = s.pending
        if t < due:
            return
        if state.get("live"):
            X = np.linalg.inv(o["world_T_camera"])
            for l, p in state["live"].points.items():
                q = X[:3, :3] @ [*p, TOP + 0.004] + X[:3, 3]
                c = (
                    (
                        int(q[0] / q[2] * FOCAL + CW / 2),
                        int(q[1] / q[2] * FOCAL + CH / 2),
                    )
                    if q[2] > 0.1
                    else (-9, -9)
                )
                cv2.circle(o["image"], c, 11, (0, 0, 0), 4)
                cv2.circle(o["image"], c, 11, (255, 220, 40), 2)
        s.pending = None
        s.count += 1
        video.seen = o["image"]
        s.log.append(
            (
                round(taken, 3),
                round(o["took"], 3),
                len(o["keypoints"]),
                state["doing"],
                o.get("failed_at"),
            )
        )
        s.latest = o
        s.kept = [
            *getattr(s, "kept", []),
            (
                taken,
                None if o["edges"] is None else o["edges"].outline[:, :2],
                o["keypoints"],
                {l: p.copy() for l, p in state["live"].points.items()}
                if state.get("live")
                else None,
            ),
        ]
        video.count = (
            s.count,
            1 / np.mean([b[0] - a[0] for a, b in zip(s.log[-12:], s.log[-11:])])
            if len(s.log) > 2
            else 0.0,
        )
        if s.reader and s.known is None:
            v = s.reader(o)
            if LOOKS_ALWAYS and v is None:
                s.seen = []
            elif v is not None:
                s.seen = [*s.seen, v]
            middle = {
                l: np.median([w[l] for w in s.seen], axis=0) for l in (v or {})
            }  # one picture in which RoboKudo is wrong does not count
            agreeing = [
                w
                for w in s.seen[-2 * LOOKS_NEEDED :]
                if v and max(np.linalg.norm(w[l] - middle[l]) for l in v) < s.agree
            ]
            if v is not None and len(agreeing) >= LOOKS_NEEDED:
                s.known = (
                    {l: np.median([w[l] for w in agreeing], axis=0) for l in v},
                    o,
                )
                print(
                    "  known t=%.1f, RoboKudo result %d: %s"
                    % (
                        t,
                        s.count,
                        {
                            str(getattr(l, "name", l)): np.round(q, 3).tolist()
                            for l, q in v.items()
                        },
                    ),
                    flush=True,
                )
        if state.get("live"):
            state["live"].result(t, taken, o)
        if state.get("slide"):
            state["slide"].result(t, taken, o)


@dataclass(eq=False, repr=False, kw_only=True)
class Knows(TickCounter):
    """
    Done as soon as two results in a row agree on where everything needed lies.
    """

    def _reached_target(self):
        return sight.known is not None


class Tug:
    """
    Somebody pulls at a point of the T-shirt while the robot works.
    """

    def __init__(s, k):
        q = json.loads(os.environ.get("TUG", "[]"))
        s.q = next(
            (x for x in (q if isinstance(q, list) else [q]) if x["stage"] == k), None
        )
        s.t = None

    def __call__(s, t):
        if (
            s.q is None
            or not state["stage"].nodes
            or state["stage"].nodes[s.q["step"]].life_cycle_state
            == LifeCycleValue.NOT_STARTED
        ):
            return
        s.t = s.t or t + s.q.get("wait", 0)
        u = (t - s.t) / s.q["seconds"]
        if u < 0:
            return
        d = S._mj_data
        i = S._mj_model.body_mocapid[
            mujoco.mj_name2id(S._mj_model, mujoco.mjtObj.mjOBJ_BODY, "somebody")
        ]
        if not hasattr(s, "at"):
            v = int(
                np.argmin(
                    np.linalg.norm(engine.positions[:, :2] - s.q["at"], axis=1)
                    - engine.positions[:, 2]
                )
            )
            s.at = engine.positions[v].copy()
            d.mocap_pos[i] = s.at
            mujoco.mj_kinematics(S._mj_model, d)
            S.pin_flex_vertices(
                flex_name=sheet.name,
                body_name="somebody",
                body_P_centre=[0, 0, 0],
                radius=0.02,
            )
            s.before = engine.positions.copy()
            print("  t=%.1f somebody pulls at the T-shirt" % t, flush=True)
        if u <= 1:
            S._mj_data.mocap_pos[i] = (
                s.at + np.array([*s.q["by"], 0.0]) * (1 - math.cos(math.pi * u)) / 2
            )
            return
        engine.grips = [g for g in engine.grips if g.body_name != "somebody"]
        engine._apply_grips()
        S._mj_data.mocap_pos[i] = [-3, -3, -1]
        w = engine.positions
        m = lambda *n: np.mean(
            [w[VERTEX[l]][:2] - s.before[VERTEX[l]][:2] for l in n], axis=0
        )
        print(
            "  t=%.1f lets go: neck moved by cm %s, hem by %s"
            % (
                t,
                (100 * m(LM.LEFT_COLLAR, LM.RIGHT_COLLAR)).round(1),
                (100 * m(LM.LEFT_HEM, LM.RIGHT_HEM)).round(1),
            ),
            flush=True,
        )
        s.q = None


def rim(outline, z=0.03):
    h = ConvexHull(outline).vertices
    q = np.vstack([outline[h], (outline[h] + outline[h].mean(0)) / 2])
    return np.c_[q, np.full(len(q), TOP + z)]


RESUME = os.environ.get("RESUME")
READY_ = False
EXPECTED = np.array(
    [
        [x, y]
        for x in (-0.45, -0.2, 0.03)
        for y in (CY - 0.3, CY - 0.1, CY + 0.1, CY + 0.3)
    ]
)
INSIDE = float(os.environ.get("INSIDE", 0.001))
CORNER_XY = np.array([-0.56, 1.17])
PACKET = {}
NEAR = 1.15


def camera_distance(o, p):
    X = world.compute_forward_kinematics_np(root=world.root, tip=camera.root)[:3, 3]
    return float(np.linalg.norm(X - [*p, TOP]))


def spread(o):
    """
    Neck and hem of the T-shirt lying flat, as soon as one picture shows them all from
    close enough.
    """
    k = o["keypoints"]
    if (
        o["edges"] is None
        or not all(
            k.get(n, (0, 0, 0, 0))[3] >= 0.5 for n in ("neck_left", "neck_right")
        )
        or max(k.get(n, (0, 0, 0, 0))[3] for n in ("waist_left", "waist_right")) < 0.4
    ):
        return None
    n = [np.array(k[q][:2]) for q in ("neck_left", "neck_right")]
    if camera_distance(o, (n[0] + n[1]) / 2) > NEAR:
        return None
    l, r = sorted(
        hem_corners_flat(k, o["edges"], (n[0] + n[1]) / 2), key=lambda p: p[1]
    )
    w = np.linalg.norm(l - r)
    d = np.linalg.norm((l + r) / 2 - (n[0] + n[1]) / 2)
    if not (
        0.28 < w < 0.46 and 0.35 < d < 0.55 and 0.05 < np.linalg.norm(n[0] - n[1]) < 0.2
    ):
        return None  # not the proportions of a T-shirt this large
    middle = k.get("neck_middle", (0, 0, 0, 0))
    if not LOOKS_ALWAYS and middle[3] >= 0.4:
        off = middle[1] - (n[0] + n[1])[1] / 2
        n = [q + [0, off] for q in n]  # surer than the two points beside it
    for q in n:
        q[0] = min(q[0], 0.0)  # cloth that hangs down is pinched at the desk's edge
    return {
        LM.LEFT_COLLAR: n[0],
        LM.RIGHT_COLLAR: n[1],
        LM.LEFT_HEM: l,
        LM.RIGHT_HEM: r,
    }


def corners(
    o,
):  # RoboKudo's left and right depend on the view, so the hem's corners are matched by where they were
    if o["edges"] is None:
        return None
    p = shape.hem_corners(
        o["keypoints"],
        [q.to_np()[:2] for e in o["edges"].edges for q in (e.start, e.end)],
        width,
        l0,
        r0,
        o["edges"].outline[:, :2],
    )
    return (
        p
        if p and max(np.linalg.norm(p[0] - l0), np.linalg.norm(p[1] - r0)) < 0.10
        else None
    )  # the hem lay still since the first fold


def folded(o):
    p = corners(o)
    return p and {LM.LEFT_HEM: p[0], LM.RIGHT_HEM: p[1]}


UPWARD = float(
    os.environ.get("UPWARD", 0.14)
)  # m from the hem up the side to where the second fold takes hold
THICKEST = 0.018  # m of cloth the fingers can take hold of from above


def choose_thin_place(o, l, r):
    """
    Moves the grasp of the second fold along the side to where the depth camera sees no
    pile, as the fingers would land on one and take only the upper layers.
    """
    global UPWARD
    q = cloud(o)
    wanted, seen = UPWARD, {}
    for up in sorted(np.arange(0.08, 0.201, 0.01), key=lambda u: abs(u - wanted)):
        UPWARD = float(up)
        at = inside(l, r)[0]
        n = q[
            (abs(q[:, 0] - at[0]) < 0.015)
            & (q[:, 1] > at[1])
            & (q[:, 1] < at[1] + 0.03)
            & (q[:, 2] > TOP - 0.01)
            & (q[:, 2] < TOP + 0.1)
        ]
        if len(n) < 10:
            continue
        seen[round(UPWARD, 2)] = float(np.percentile(n[:, 2], 90) - TOP)
        if seen[round(UPWARD, 2)] < THICKEST:
            break
    else:
        UPWARD = min(seen, key=seen.get, default=wanted)
    print(
        "  takes hold %.0f cm above the hem; cloth there, mm: %s"
        % (100 * UPWARD, {u: round(1000 * h) for u, h in seen.items()}),
        flush=True,
    )


def inside(l, r):
    along = (r - l) / np.linalg.norm(r - l)
    inward = np.array([-along[1], along[0]])
    inward *= np.sign(inward[0])
    up = inward * UPWARD
    return (
        l + along * INSIDE + up,
        r - along * INSIDE + up,
    )  # inside the corners, so the fingers close on cloth, and up the side, so the smooth table does not let the packet turn


def side(o):
    p = folded(o)
    if p is None:
        return None
    a, b = inside(p[LM.LEFT_HEM], p[LM.RIGHT_HEM])
    return {LM.LEFT_HEM: a, LM.RIGHT_HEM: b}


WHOLE = [spread, side]


def extent(o):
    q = o["edges"].outline[:, :2]
    return np.percentile(q, 2, axis=0), np.percentile(q, 98, axis=0)


def packet(o):
    if o["edges"] is None or len(o["edges"].outline) < 40:
        return None
    low, high = extent(o)
    return (
        {"low": low, "high": high}
        if 0.15 < high[0] - low[0] < 0.42 and 0.12 < high[1] - low[1] < 0.42
        else None
    )


def observe(doing, points, following, reader, fallbacks=2, agree=0.02):
    """
    Moves on towards the next grasp by a way that shows the T-shirt, and stops as soon
    as RoboKudo knows what is needed.
    """
    video.text = state["doing"] = doing
    sight.expect(reader, agree)
    start = views.read(S._mj_data)
    t0 = S._mj_data.time
    m = points.mean(0)
    tried = 0
    for x in ((0, 0.08, 0.16, 0.24), (0.16, 0.24, 0.32), (0.24, 0.32, 0.40))[
        : 1 + fallbacks
    ]:
        v = views.nearest(
            start,
            {**following, **{h: start[h] for h in HEAD_JOINTS}},
            points,
            SWUNG,
            x,
            (-0.3, -0.15, 0, 0.15, 0.3),
            (-0.5, -0.25, 0, 0.25, 0.5),
        )
        if not v:
            continue
        _, q, how = v
        tried += 1
        run(
            Parallel(
                minimum_success=1,
                nodes=[
                    Knows(),
                    Sequence(
                        nodes=[
                            Parallel(
                                nodes=[
                                    NavigateAction(
                                        planar_goal_pose=pose(*(q[b] for b in BASE))
                                    ),
                                    joints({j: q[j] for j in ARM_JOINTS}, 0.12),
                                    LookAtWhileDrivingAction(
                                        look_target=Pose3Dimensional.from_xyz_rpy(
                                            x=float(m[0]),
                                            y=float(m[1]),
                                            z=float(m[2]),
                                            reference_frame=world.root,
                                        )
                                    ),
                                ]
                            ),
                            CountSimulationTimeSeconds(seconds=1.0),
                        ]
                    ),
                ],
            )
        )
        if sight.known:
            break
        print("  not known yet, looks from elsewhere", flush=True)
    print(
        "%s: %.1f s, %s"
        % (doing, S._mj_data.time - t0, "known" if sight.known else "not known"),
        how if tried else "",
        flush=True,
    )
    known, sight.reader = sight.known, None
    return known


def save(name, more={}):
    pickle.dump(
        dict(more, snapshot=sim.take_snapshot(), l0=l0, r0=r0, width=width),
        open(OUT / f"{name}.pkl", "wb"),
    )


def fold(k, known):
    """
    Makes a stage, and starts it over if the cloth slips out of the fingers.
    """
    global l0, r0
    for attempt in range(int(os.environ.get("ATTEMPTS", 3))):
        points, o = known
        landmarks({l: np.array([*p, TOP]) for l, p in points.items()})
        state["doing"] = TEXT[k]
        k == 0 and aim_at_collar(
            o, float((points[LM.LEFT_COLLAR] + points[LM.RIGHT_COLLAR])[1] / 2)
        )
        try:
            stage(k, o, points)
            return
        except SlippedOut:
            print(
                "t=%.1f the cloth slipped out, tries again" % S._mj_data.time,
                flush=True,
            )
            motor(False)
            state["each_step"] = []
            state["stage"] = state["live"] = state["closing"] = None
            known = look_for(k)
            if known is None:
                raise SystemExit("T-shirt lost")
    if "ATTEMPTS" in os.environ:
        raise SystemExit("given up")


def look_for(k):
    if k == 0:
        return observe(
            "looks for the T-shirt on the way",
            np.c_[EXPECTED, np.full(len(EXPECTED), TOP)],
            reaching((0, CY)),
            spread,
        )
    half = np.array([l0, r0, r0 + [0.24, 0], l0 + [0.24, 0]])
    return observe(
        "moves on, watching the hem",
        rim(half),
        reaching(inside(l0, r0)[0]),
        side,
        agree=0.025,
    )


if __name__ == "__main__":
    try:
        if RESUME:
            kept = pickle.load(open(RESUME, "rb"))
            vars(kept["snapshot"].cloth_state).setdefault(
                "loaded_body_ids", np.empty(0, np.int64)
            )
            sim.restore_snapshot(snapshot=kept["snapshot"])
            l0, r0, width = kept["l0"], kept["r0"], kept["width"]
            print("resumed at t=%.1f" % S._mj_data.time, flush=True)
            READY_ = "ready" in RESUME
        else:
            sim.step_simulation(duration=timedelta(seconds=0.02))
        eyes.look = timed("RoboKudo", eyes.look)
        picture = timed("picture and RoboKudo", picture)
        for _ in range(3):
            picture()  # RoboKudo runs before the robot starts
        twin = TwinClient() if os.environ.get("TWIN", "0") == "1" else None
        SPENT.clear()
        began = (time.perf_counter(), S._mj_data.time)
        eyes.passes = eyes.found = 0
        sight = Shirt()
        if not RESUME or READY_:
            video.text = "RoboKudo runs, T-shirt laid out"
            sim.step_simulation(duration=timedelta(seconds=0.3))
            measure("laid out")
            known = look_for(0)
            if known is None:
                raise SystemExit("T-shirt not seen")
            l0, r0 = known[0][LM.LEFT_HEM], known[0][LM.RIGHT_HEM]
            width = np.linalg.norm(l0 - r0)
            lay_out_twin(l0, r0)
            save("ready")
            fold(0, known)
            l0, r0 = (np.array(shirt_at[l][:2]) for l in (LM.LEFT_HEM, LM.RIGHT_HEM))
            save("folded_once")
            if "STOP1" in os.environ:
                raise SystemExit(0)
        if not (RESUME and "twice" in RESUME):
            known = look_for(1)
            known = known or (
                {l: q for l, q in zip((LM.LEFT_HEM, LM.RIGHT_HEM), inside(l0, r0))},
                sight.latest,
            )
            if not LOOKS_ALWAYS and known[1]["edges"] is not None:
                l, r = known[0][LM.LEFT_HEM], known[0][LM.RIGHT_HEM]
                off = (l + r - sum(inside(l0, r0))) / 2
                l0, r0 = l0 + off, r0 + off  # the hem as seen now
                choose_thin_place(known[1], l0, r0)
                known = (
                    dict(zip((LM.LEFT_HEM, LM.RIGHT_HEM), inside(l0, r0))),
                    known[1],
                )
            fold(1, known)
            save("folded_twice")
            if "STOP2" in os.environ:
                raise SystemExit(0)
        half = np.array([r0, r0 + [0.24, 0], r0 + [0.24, -0.24], r0 - [0, 0.24]])
        goal = half.mean(0)
        for i in range(3):  # pushes once more if the packet lags behind
            known = observe(
                "moves on, watching the packet",
                rim(half),
                reaching(goal),
                packet,
                fallbacks=1 if i == 0 else 0,
            )
            if known is None:
                break
            low, high = known[0]["low"], known[0]["high"]
            PACKET.setdefault("size", high - low)
            middle = (low + high) / 2
            way = np.array([CORNER_XY[0] - low[0], CORNER_XY[1] - high[1]])
            print(
                "packet seen from",
                low.round(3),
                "to",
                high.round(3),
                "%.1f cm from the corner" % (100 * np.linalg.norm(way)),
                flush=True,
            )
            if np.linalg.norm(way) < 0.05:
                break
            state["doing"] = "3. pushes the packet, watching it"
            behind = middle - way / np.linalg.norm(way) * float(
                os.environ.get("BEHIND", 0.02)
            )
            slide("3. pushes the folded T-shirt into the corner", behind, behind + way)
            seen = known[1]["edges"].outline[:, :2]
            half = seen[:: max(1, len(seen) // 12)] + way
            goal = middle + way
        video.text = "folded, room for the next T-shirt"
        state["doing"] = "end"
        sim.step_simulation(duration=timedelta(seconds=1.0))
        measure("end")
        w = engine.positions[:, :2]
        d = np.linalg.norm(w[::25, None] - start[None, ::50, :2], axis=2).min()
        print(
            "the next T-shirt laid out like the first one would lie %.1f cm from the packet"
            % (100 * d),
            flush=True,
        )
    finally:
        pickle.dump(trace, open(OUT / "trace.pkl", "wb"))
        twin and twin("finish")
        twin and twin.c.close()
        twin and twin.process.wait(60)
        pickle.dump(getattr(sight, "kept", []), open(OUT / "seen.pkl", "wb"))
        log["perception"] = sight.log if sight else []
        state.get("filling") and print(
            "wall: arm taken out of the picture in %.1f ms"
            % (1000 * np.mean(state["filling"][3:])),
            flush=True,
        )
        if sight and sight.log:
            g = np.array([b[0] - a[0] for a, b in zip(sight.log, sight.log[1:])])
            print(
                "wall: RoboKudo gave %d results, %.1f per second, longest gap %.2f s, %d with the T-shirt"
                % (
                    sight.count,
                    1 / g.mean(),
                    g.max(),
                    sum(x[2] > 0 for x in sight.log),
                ),
                flush=True,
            )
        pickle.dump(
            (getattr(video, "moments", []), getattr(video, "pictures", {})),
            open(OUT / "moments.pkl", "wb"),
        )
        mujoco.mj_saveModel(S._mj_model, str(OUT / "scene.mjb"))
        (OUT / "log.json").write_text(json.dumps(log, indent=1))
        q_ = SPENT
        n_ = S._mj_data.time - began[1]
        print(
            "wall: per simulated second",
            {k: round(v / n_, 2) for k, v in q_.items()},
            "all %.2f" % ((time.perf_counter() - began[0]) / n_),
            flush=True,
        )
        print(
            "wall %.0f s (cloth %.0f s), simulated %.1f s"
            % (time.time() - wall, engine.computing_time, S._mj_data.time),
            flush=True,
        )
