# Training the network that finds obstructions

The scripts behind the network of `LearnedFinder` in `robokudo.annotators.obstruction`. It gets a color image and the outline the robot's joints tell, and gives how likely each pixel shows the robot and a person.

These are the scripts as they were used. They are dense and do not follow the rules of `AGENTS.md`, so they are not meant for a pull request. All of them read and write the folder `work` of the directory they are started in.

## Where the pictures come from

No picture was labelled by hand. Every training picture is put together from:

| What | From | Outline from |
|---|---|---|
| the real HSR's arm | recordings of the head camera with `/joint_states` and `/tf` | the joints, moved to the nearest edges in the picture |
| the arm in other postures | MuJoCo, often with the black gripper and base of the real robot | the simulation |
| people, mostly arms and hands | COCO val2017, cut-outs with at least 20 % skin | COCO |
| garments, often recolored, half of them to black | aRTF Clothes, training places | aRTF Clothes |
| backgrounds | aRTF Clothes, generated photos, COCO pictures without people | |

Garments and things lying about are never labelled, so the network learns to leave them.

## Order

```bash
python extract_recordings.py work/real 15 BAG...      # needs ROS 2, the others RoboKudo's environment
python label_recordings.py && python joint_outlines.py
HSR_SCENE=scene.mjb python render_arms.py 3000 1      # a MuJoCo scene with the HSR, camera 0 being its head camera
python cut_out_people.py && python skin_shares.py && python cut_out_garments.py
python train.py NAME large 1 12000
python score.py NAME large 1
python export.py NAME large 1 obstruction.pt2
```

The recordings named in `TEST_BAGS` of `scenes.py`, and the places 7 to 9 of aRTF Clothes, are never trained on.

## Results

On recordings and places never trained on (IoU is the share of agreement with the label, 1 being all):

| | robot, real recordings | robot over real garments | people over real garments | uncovered garment removed by mistake | black garment removed by mistake |
|---|---|---|---|---|---|
| joints alone | 0.83 | | | | |
| round 1, picture only | 0.85 | 0.92 | 0.89 | | |
| **round 2, large** (0.8 million weights) | **0.92** | **0.96** | **0.92** | 0.04 % | 0.12 % |
| round 3, small (0.2 million weights) | 0.92 | 0.94 | 0.87 | 0.00 % | 0.00 % |
| round 3, large | 0.91 | 0.95 | 0.91 | 0.20 % | 0.05 % |

Round 2 is in use. It was trained for 10,000 steps with 3,000 rendered arms, whose base was always white. Rounds 2 and 3 also got the outline told by the joints, and count what lies 10 pixels inside of it as the robot.

- The labels of the real recordings count a finger as robot even where the object it holds hides it, so the first column cannot reach 1.
- "Garments" are real pictures with an arm or a person pasted in. No recording of an arm over a real T-shirt was available.
- The networks take 1.5 ms on an RTX 4070, both annotators together 8 ms, or 5 ms with the joints alone.
