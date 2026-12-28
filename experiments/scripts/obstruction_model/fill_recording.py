"""
Runs the annotators on a real sequence: fill_real.py PREFIX OUT [model.pt2]
"""

import sys, time
from posed_robot import *
from robokudo.cas import CAS, CASViews
from robokudo.types.cv import ColorToDepthRatio
from robokudo.types.annotation import Plane
from robokudo.annotators.obstruction.obstruction_finder import RobotFinder
from robokudo.annotators.obstruction.surface_memory import RememberedSurface
from robokudo.annotators.obstruction.obstruction_annotator import ObstructionAnnotator
from robokudo.annotators.obstruction.obstruction_filler import ObstructionFiller
from robokudo.annotators.outputs import AnnotatorOutputs, AnnotatorOutputPerPipelineMap
from robokudo.pipeline import Pipeline
from py_trees.blackboard import Blackboard
import imageio.v2 as imageio
from semantic_digital_twin.world_description.connections import OmniDrive

prefix, out = sys.argv[1:3]
Blackboard().set(
    "annotator_output_pipeline_map_buffer", AnnotatorOutputPerPipelineMap()
)
finder, filler = ObstructionAnnotator(), ObstructionFiller()
if len(sys.argv) > 3:
    from robokudo.annotators.obstruction.learned_finder import LearnedFinder
    from pathlib import Path

    finder.descriptor.parameters.finder = LearnedFinder(model_file=Path(sys.argv[3]))
filler.descriptor.parameters.background_sources = [RememberedSurface()]
P = []
for a in (finder, filler):
    p = Pipeline(name="p%d" % len(P))
    p.add_child(a)
    p.world = world
    Blackboard().get("annotator_output_pipeline_map_buffer").map[p.name] = (
        AnnotatorOutputs()
    )
    P.append(p)
F = sorted(x[:-4] for x in glob.glob(f"work/seq/{prefix}*.png"))
H0 = float(os.environ.get("HEIGHT", "0"))
w = imageio.get_writer(out, fps=7.5, codec="libx264", quality=8, macro_block_size=8)
Tm = {}
print(type(robot.root.parent_connection).__name__)
for n, f in enumerate(F):
    q = np.load(f + ".npz", allow_pickle=True)
    im = cv2.imread(f + ".png")
    W, X = q["W"], q["X"]
    base = W @ np.linalg.inv(X)
    robot.root.parent_connection.origin = T(
        data=base, reference_frame=world.root, child_frame=robot.root
    )
    o = observation(dict(q["joints"]), X, q["K"])
    M = o.world_T_camera.to_np()
    up = M[:3, :3].T @ [0, 0, 1.0]
    h = M[2, 3] - H0
    c = CAS()
    c.set(view_name=CASViews.COLOR_IMAGE, value=im.copy())
    c.set(view_name=CASViews.DEPTH_IMAGE, value=q["depth"].copy())
    c.set(view_name=CASViews.COLOR_TO_DEPTH_RATIO, value=ColorToDepthRatio())
    c.camera_observation = o
    c.annotations.append(Plane(model=[*up, h]))
    for a, p in zip((finder, filler), P):
        p.cas = c
        t = time.perf_counter()
        a.update()
        Tm.setdefault(type(a).__name__, []).append(1000 * (time.perf_counter() - t))
    L = im.copy()
    ob = c.annotations[-1].is_obstructed
    k, _ = cv2.findContours(
        ob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    cv2.drawContours(L, k, -1, (40, 150, 255), 2)
    w.append_data(np.hstack([L, c.color_image])[..., ::-1])
    if n in (len(F) // 4, len(F) // 2, len(F) * 3 // 4, len(F) - 1):
        cv2.imwrite(f"{out[:-4]}_{n}.jpg", np.hstack([L, c.color_image]))
w.close()
print({k: round(float(np.median(v)), 1) for k, v in Tm.items()}, "ms", len(F))
