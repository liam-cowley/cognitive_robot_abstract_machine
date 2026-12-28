# Folding a T-shirt by friction while RoboKudo keeps looking

The simulated HSR folds a T-shirt on the desk beside the washing machine twice and pushes it into a corner of the desk. The fingers hold the cloth by friction, RoboKudo looks all the time, and Giskard's goals follow the keypoints it finds.

By default a second T-shirt of 2,000 points, the *twin*, is simulated in a process of its own. It is told only what a real robot knows: its joints, when its gripper closes on cloth and opens, where RoboKudo sees the hem at the start, and the edges the camera sees afterwards. What the arm hides from the camera is filled in from the twin before RoboKudo gets the picture.

This is the script as it was used for the experiments. It is dense and does not follow the rules of `AGENTS.md`, so it is not meant for a pull request.

## What it uses

| Branch | For |
|---|---|
| `nedo-friction-grip` | holding cloth by friction in NeDO |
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
TWIN=0 ./run.sh OUT     # fills in what the camera saw before instead
TRIAL=3 ./run.sh OUT    # a T-shirt laid out a little differently
```

A run needs about 20 minutes and 11 GB of graphics memory, as the shirt of 50,000 points is simulated about 20 times slower than real time.

## Results

| Run | Neck to hem after the first fold | Hem corners apart after the second fold |
|---|---|---|
| without the twin, three layouts | 0.3 and 1.5 cm in the two measured | 8.0, 5.0 and 0.6 cm at the end |
| with the twin, same layout twice | 1.3 and 0.8 cm | 1.8 and 19.8 cm |

- All of these runs went through to the end without the cloth slipping. The second fold is not reliable with the twin.
- Behind the arm, RoboKudo finds a hem corner within 3 cm in 52 % of the pictures of the first fold with the twin (16 % without filling in). What the camera saw before fills in better there, 76 %, as the hem lies still. In the second fold both are poor.
- On its own the twin needs 0.44 s of computing for each second.
