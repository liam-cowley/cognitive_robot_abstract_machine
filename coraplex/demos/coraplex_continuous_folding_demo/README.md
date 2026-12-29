# Folding a T-shirt by friction while RoboKudo keeps looking

The simulated HSR folds a T-shirt on the desk beside the washing machine twice and pushes it into a corner of the desk. The fingers hold the cloth by friction, RoboKudo looks all the time, and Giskard's goals follow the keypoints it finds.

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
TWIN=1 ./run.sh OUT     # fills in from the twin instead
RAW=1 ./run.sh OUT      # fills in nothing
FOLLOWS_PACKET=all ./run.sh OUT  # follows the packet even while the fingers touch it
TRIAL=3 ./run.sh OUT    # a T-shirt laid out a little differently
```

A run needs about 20 minutes and 11 GB of graphics memory, as the shirt of 50,000 points is simulated about 20 times slower than real time.

## Results

Four approaches on the same four layouts (`TRIAL` 0, 3, 5 and 7), one run each. The errors are the largest distance between the tracked and the true hem corners.

| Approach | Hem error, first fold | Hem error, second fold | Hem corners apart after the second fold, mean |
|---|---|---|---|
| **memory, follows until the hand comes down (default)** | 1.9 cm | 0.9 cm | 8.7 cm |
| memory, follows all the time | 1.7 cm | 2.8 cm | 7.1 cm |
| nothing filled in | 6.5 cm | 2.3 cm | 7.1 cm |
| twin | 25.6 cm | 10.1 cm | 13.8 cm |

- With the default, the pushed T-shirt ended 1.6 to 3.2 cm from the corner in all four runs. The other approaches were stopped after the second fold.
- A fifth run with the default, `TRIAL=0` again, went through to the end but folded badly: the hem corners stayed 25 cm apart. The first fold had left 3 cm of cloth where the second grasp takes hold, instead of about 1 cm, so the fingers got only the upper layers. The demo does not check for this.
- The packets of the first three approaches do not differ measurably. The twin is clearly worse and lost the T-shirt in one layout.
- The packet has the right outline, about 30 x 17 cm, but is crumpled. The single grip at the middle of the neck seems to bunch the shoulders.
- In the second fold RoboKudo finds the T-shirt in only 4 of 37 filled pictures, as the filling gets stripes when the head moves. The hand then relies on the last known position.
- Results from before the `nedo-layer-friction` branch do not count, as friction was several times too weak.
