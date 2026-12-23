# Garment folding demos

The HSR folds garments with one hand in MuJoCo, at the keypoints it detects with its head camera.

| Demo | What it does | Folding time in the simulation |
|---|---|---|
| `fast_fold_demo.py` | folds a T-shirt twice and slides it aside, for one T-shirt after another | about 11 s per T-shirt |
| `trousers_fold_demo.py` | lays each hem onto the waistband, folds the near side onto the far one and slides the trousers aside | about 18 s |
| `keypoint_fold_demo.py` | the first, slower T-shirt fold, which the other two build on | |

`measure_baseline.py` measures the slower T-shirt fold with the controller settings of the real HSR, to compare the fast one with it.

## Running a demo

```bash
export KEYPOINT_MODEL=/path/to/robokudo_suturo/weights/garment_keypoints_2fold
export IAI_OBJECTS_PREFIX=/path/to/iai_objects_prefix
DEMO=trousers_fold_demo.py ./run.sh OUTPUT_DIRECTORY
```

- `KEYPOINT_MODEL` can be left out when `robokudo_suturo` is installed with the model.
- `IAI_OBJECTS_PREFIX` is an ament prefix with `iai_objects` from the `ros-jazzy` branch of `iai_maps`. It can be left out when that package is installed.
- `PY` names the Python interpreter of another environment than the one set in `run.sh`.

The video and the measurements are written to `OUTPUT_DIRECTORY`. A run takes much longer than the fold itself, up to about 25 minutes.

The branch is based on the state before cram2's API changes of December 2026 and does not run on the current `main` yet.

## Credits

`trousers.obj` is derived from a pair of trousers of the [FoldNet dataset](https://huggingface.co/datasets/Bowie375/FoldNet) (Chen et al.), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: its outline was meshed anew as a coarser front and back panel, sewn along the sides of the legs.
