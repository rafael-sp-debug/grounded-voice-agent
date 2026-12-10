# Media credits

The gesture demo videos and GIFs in this folder are original renders produced with
[MuJoCo](https://mujoco.org/) (3D physics engine and renderer) by
`examples/mujoco_gesture_demo/render_demo.py`. No third-party footage is used.

Robot models come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(Google DeepMind), commit `526cc49`, using each model's `scene.xml`:

| File | Menagerie folder | Model | License |
|---|---|---|---|
| `g1_gesture_demo.mp4`, `g1_gesture_demo.gif` | `unitree_g1/` | Unitree G1 humanoid | BSD-3-Clause, Copyright (c) 2016-2023 HangZhou YuShu Technology Co., Ltd. (Unitree Robotics) |
| `apptronik_apollo_gesture_demo.mp4`, `apptronik_apollo_gesture_demo.gif` | `apptronik_apollo/` | Apptronik Apollo humanoid | Apache-2.0 |

The full license texts are in the `LICENSE` file of each Menagerie folder.
The robot is posed kinematically (scripted arm joint trajectories); the motions do not
come from the real robots' controllers.
