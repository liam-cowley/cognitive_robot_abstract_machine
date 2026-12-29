# Folding a T-shirt by friction, led by RoboKudo

The simulated HSR folds a T-shirt on the desk beside the washing machine twice and pushes it into a corner of the desk. The fingers hold the cloth by friction.

RoboKudo looks through the head camera only before and after each fold. On the way to the cloth, the camera in the hand takes over: `ClothShiftAnnotator` compares the cloth's outline with the one the head camera saw, and Giskard's goals move by the difference until the fingers close. Before the second grasp, the head camera's depth picture shows whether the first fold left a pile there; the hand then takes hold at a thinner place along the side.

## Looking all the time instead

With `LOOKS=always`, RoboKudo looks through the head camera all the time, Giskard's goals follow the keypoints it finds, and the hand camera is not used.

What the arm hides from the camera is filled in from what the camera saw there before, so RoboKudo gets a picture without the robot. In the second fold, the goals follow RoboKudo only until the hand comes down to the cloth. After that the packet moves only because the fingers touch it, and following it would chase the hand's own effect.

With `TWIN=1`, a second T-shirt of 2,000 points, the *twin*, is simulated in a process of its own and used for the filling instead. It is told only what a real robot knows: its joints, when its gripper closes on cloth and opens, where RoboKudo sees the hem at the start, and the edges the camera sees afterwards.

This is the script as it was used for the experiments. It is dense and does not follow the rules of `AGENTS.md`, so it is not meant for a pull request.

## What it uses

| Branch | For |
|---|---|
| `nedo-friction-grip` | holding cloth by friction in NeDO |
| `nedo-layer-friction` | full friction with the table and between layers of the fine T-shirt |
| `nedo-fast-mode-fix` | NeDO's recorded steps while nothing is held |
| `coraplex-folding-actions` | `FoldStageAction` and `TwoFoldAction` |
| `robokudo-hand-camera-cloth` | `ClothShiftAnnotator`, and `ObstructionAnnotator` to leave out the fingers |
| `robokudo-keypoint-tracking` | the keypoint filter as an annotator; the demo still has its own copy in `tracker.py` |

## Getting ready

1. Install [NeDO](https://github.com/zhojyu/nedo) and `warp-lang`. Its weights are for research only. Set `NEDO_CHECKPOINT` to `checkpoints/2026-12-05.pt`.
2. Set `GARMENT_KEYPOINT_MODEL` to the folder `weights/garment_keypoints_2fold` of `robokudo_suturo`.
3. Get `green_tshirt_40k.obj` from RGBench (CC BY 4.0), set `FOLD_DEMO_DATA` to a folder of your choice and run

   ```bash
   python fine_shirt.py green_tshirt_40k.obj $FOLD_DEMO_DATA
   python coarser_shirts.py $FOLD_DEMO_DATA 2000
   ```

## Running

```bash
./run.sh OUT
TRIAL=3 ./run.sh OUT                  # a T-shirt laid out a little differently
HEAD_OFF='[0.02,-0.02]' ./run.sh OUT  # the head camera's position is wrong by this many metres
HAND_CAMERA=0 ./run.sh OUT            # without the hand camera
LOOKS=always ./run.sh OUT             # the head camera looks all the time
LOOKS=always TWIN=1 ./run.sh OUT      # and the twin fills in what the arm hides
LOOKS=always RAW=1 ./run.sh OUT       # and nothing is filled in
LOOKS=always FOLLOWS_PACKET=all ./run.sh OUT  # and follows the packet even while the fingers touch it
```

A run needs about 20 minutes and 11 GB of graphics memory, as the shirt of 50,000 points is simulated about 20 times slower than real time.

## Results with the hand camera

The head camera's position was wrong by 2 to 3 cm on purpose. One run each on four layouts.

Hem corners apart at the end:

| `TRIAL` | `HEAD_OFF`, cm | With the hand camera | Again, with a corrected `ClothShiftAnnotator` | Without the hand camera |
|---|---|---|---|---|
| 5 | 2.0, -2.0 | 2.0 cm | 11.6 cm | no fold, slipped 6 times |
| 3 | 1.5, 2.5 | 1.3 cm | 0.7 cm | first fold failed, slipped 3 times |
| 0 | -2.0, 2.0 | 6.8 cm | 7.3 cm | 9.3 cm after the second fold |
| 7 | -2.5, -1.5 | 2.5 cm | 3.3 cm | second fold failed, slipped 3 times |

- The correction of the annotator did not change how well it measures: on the same recorded pictures, both versions are 1 to 7 mm off in the median. The difference in `TRIAL=5` shows how much one run can differ from the next.
- With the hand camera, the fingers closed 1 to 6 mm from the middle of the neck, without it 16 to 27 mm. All eight runs completed both folds. The runs without it were stopped after the second fold.
- `TRIAL` 0 and 7 were repeated after a fix. Before it, the correction moved the first grasp past the desk's edge: `TRIAL=7` failed its first fold, `TRIAL=0` ended with the hem corners 8.5 cm apart.
- The T-shirt ended 2.9, 4.2, 8.6 and 2.9 cm from the corner (in the order of the table). In `TRIAL=0` the head camera did not recognise it after the push, so it was not pushed again. In the second round it ended 1.2, 4.0, 26.1 and 2.1 cm from the corner; `TRIAL=0` was again not recognised, this time after two short pushes.
- When the head camera's error points towards the desk (`TRIAL` 0 and 7), it does not see the collar hanging down, although 3 cm do. The robot then gathers a pleat on the desk instead of taking the hanging edge.
- The outline is found from above. When the hand looks along the desk, at the end of the first approach, the last result is kept.
- Nothing was tried on the real robot yet.

## Results with the head camera looking all the time

Four approaches on the same four layouts (`TRIAL` 0, 3, 5 and 7), one run each. The errors are the largest distance between the tracked and the true hem corners.

| Approach | Hem error, first fold | Hem error, second fold | Hem corners apart after the second fold, mean |
|---|---|---|---|
| **memory, follows until the hand comes down** | 1.9 cm | 0.9 cm | 8.7 cm |
| memory, follows all the time | 1.7 cm | 2.8 cm | 7.1 cm |
| nothing filled in | 6.5 cm | 2.3 cm | 7.1 cm |
| twin | 25.6 cm | 10.1 cm | 13.8 cm |

- With the first approach, the pushed T-shirt ended 1.6 to 3.2 cm from the corner in all four runs. The other approaches were stopped after the second fold.
- A fifth run with it, `TRIAL=0` again, went through to the end but folded badly: the hem corners stayed 25 cm apart. The first fold had left 3 cm of cloth where the second grasp takes hold, instead of about 1 cm, so the fingers got only the upper layers. The demo now checks for such a pile; from the same state, the hem corners then ended 3.7 cm apart.
- The packets of the first three approaches do not differ measurably. The twin is clearly worse and lost the T-shirt in one layout.
- The packet has the right outline, about 30 x 17 cm, but is crumpled. The single grip at the middle of the neck seems to bunch the shoulders.
- In the second fold RoboKudo finds the T-shirt in only 4 of 37 filled pictures, as the filling gets stripes when the head moves. The hand then relies on the last known position.
- Results from before the `nedo-layer-friction` branch do not count, as friction was several times too weak.
