# Self-Driving Bike

[한국어 README](README.ko.md)

A conditional flow matching planner proposes 20 paths for the next five seconds. A recurrent controller follows the selected path by issuing steering and speed commands at 50 Hz. Both models run on CPU. [Flow planner](https://huggingface.co/namduhus/self-driving-bike-flow-planner) · [GRU controller](https://huggingface.co/namduhus/self-driving-bike-gru-controller)

## How the models learn

**Flow planner.** The planner learns through offline behavior cloning from the Stanford Drone Dataset. Each demonstration pairs the local map, recent motion, nearby agents and goal with the cyclist’s recorded path over the next five seconds. For conditional flow matching, we interpolate between Gaussian noise and the normalized path at a randomly sampled flow time. The model minimizes the mean squared error between its predicted flow velocity and the target velocity (the path minus the noise). At inference, it draws 20 independent noise samples for the same scene and integrates each for 10 Euler steps to produce 20 candidate paths.

**GRU controller.** We trained a teacher policy with Proximal Policy Optimization (PPO) in Isaac Sim, then trained the GRU student through DAgger-style on-policy distillation. The student drove the simulated bicycle. At each state it visited, the teacher supplied target steering and speed commands using the simulator state. Each iteration used the latest rollouts to minimize the mean squared error between the student’s commands and the teacher’s targets.

## Campus evaluation

In a closed-loop MuJoCo simulation, the bicycle reached the goal in **446 of 447 episodes (99.8%)**. **Zero falls** were recorded, and one episode timed out. Arrival required the bicycle's center to come within 2 m of the goal. Pedestrians followed recorded tracks, and the planner received ground-truth agent positions.

| Goal arrivals | Recorded falls |
|---|---|
| ![446 / 447 (99.8%)](media/campus-arrival-rate.png) | ![0 / 447](media/campus-fall-count.png) |

The default selector brought the bicycle within 0.6 m of a pedestrian's center at least once in **130 of 447 episodes (29.1%)**. The log contains two selector runs per episode. Filter on `mode == "baseline"` to reproduce these counts. These are simulation results. [Episode logs](benchmark/pedestrian-yield/extended-radius/full/episodes.json) · [Paired evaluation](benchmark/pedestrian-yield/extended-radius/full/README.md)

## Ride videos

| Campus trajectory comparison | First-person LiDAR | Seoul aerial view |
|---|---|---|
| [![Campus trajectory comparison](media/campus-trajectories.jpg)](media/campus-trajectories.mp4) | [![First-person LiDAR](media/first-person-lidar.jpg)](media/first-person-lidar.mp4) | [![Seoul aerial view](media/seoul-aerial.jpg)](media/seoul-aerial.mp4) |
| [MP4](https://raw.githubusercontent.com/namduhus/self-driving-bike/main/media/campus-trajectories.mp4) | [MP4](https://raw.githubusercontent.com/namduhus/self-driving-bike/main/media/first-person-lidar.mp4) | [MP4](https://raw.githubusercontent.com/namduhus/self-driving-bike/main/media/seoul-aerial.mp4) |

- **Campus trajectories.** Three Isaac Sim rides overlay the A* global route (dotted), a recorded cyclist's track (blue dashes) and the student bicycle's track (orange) on Stanford campus imagery. Circles mark starts and stars mark goals.
- **First-person LiDAR.** The forward-facing 180° sensor detects pedestrians in Yeouido. Blue boxes show detections and distances. White dots show candidate paths, yellow dots the A* route and cyan dots the selected path.
- **Seoul aerial view.** Side-by-side views of Yeouido and Banpo mark the bicycle, its LiDAR field of view and nearby pedestrians as the simulated bicycle moves.

## Run on CPU

Use Python 3.12 and uv. From a fresh checkout:

```bash
git clone https://github.com/namduhus/self-driving-bike.git
cd self-driving-bike
uv sync --locked --python 3.12
```

Download the two public model revisions and run their synthetic-input examples:

```bash
uvx --from huggingface_hub hf download namduhus/self-driving-bike-flow-planner --revision 8a73fec36ab2aa77a74b79fd28c5b4aa4d0e46e7 --local-dir models/self-driving-bike-flow-planner
uvx --from huggingface_hub hf download namduhus/self-driving-bike-gru-controller --revision 832290ad485fb94aa1ef12911841b6cc7e4c3518 --local-dir models/self-driving-bike-gru-controller
uv run python scripts/infer_planner.py
uv run python scripts/infer_controller.py
```

The planner returns an array of shape `(1, 20, 20, 2)` (batch, candidates, waypoints, coordinates). The controller maps a 33-value observation to two actions. To run the reference bicycle scene for one second without weights or external data:

```bash
uv run python - <<'PYTHON'
import mujoco

model = mujoco.MjModel.from_xml_path("assets/bicycles/benchmark_scene.xml")
state = mujoco.MjData(model)
state.actuator("rear_drive").ctrl[0] = 5.0
mujoco.mj_step(model, state, nstep=1000)
print(f"{state.time:.2f} s, {state.qpos[0]:.3f} m")
PYTHON
```

The reference bicycle advances approximately 1.38 m. The campus evaluation uses the equipped electric bicycle. Its dynamics are estimated from component masses, geometry and mounting positions. [Reference scene](assets/bicycles/benchmark_scene.xml) · [Base bicycle](configs/bicycle/base_bicycle.yaml) · [Equipped bicycle](configs/bicycle/equipped_bicycle.yaml)

To replay campus episodes, also supply the Stanford Drone Dataset per-video `annotations.txt` and `reference.jpg`, and the matching `estimated_scales.yaml` at the paths in the SDD configuration. The benchmark directory contains separate evaluations of candidate paths, bicycle control and the combined system. [SDD configuration](configs/sdd.yaml) · [Simulation settings](configs/mujoco.yaml) · [Benchmarks](benchmark/README.md)

## Licenses and credits

Project code, runtime configurations and bicycle definitions (YAML and MJCF) use the MIT License. The planner weights and normalization statistics use CC BY-NC-SA 3.0. The controller weights use CC BY-NC 4.0. [Code license](LICENSE) · [Planner model card](https://huggingface.co/namduhus/self-driving-bike-flow-planner) · [Controller model card](https://huggingface.co/namduhus/self-driving-bike-gru-controller)

- **Stanford Drone Dataset.** A. Robicquet, A. Sadeghian, A. Alahi and S. Savarese, ECCV 2016. The campus video and its preview overlay simulated and recorded paths on SDD aerial images. These adaptations are shared under CC BY-NC-SA 3.0. [Dataset and paper](https://cvgl.stanford.edu/projects/uav_data/) · [License](https://creativecommons.org/licenses/by-nc-sa/3.0/)
- **Seoul videos and previews.** Aerial imagery and buildings from VWorld, Republic of Korea Ministry of Land, Infrastructure and Transport. Road geometry © OpenStreetMap contributors, used to reconstruct the simulated scenes. [VWorld](https://www.vworld.kr/) · [OpenStreetMap attribution and license](https://www.openstreetmap.org/copyright)
- **Cyclist Top-View Dataset v2.** A. Mukbil, Y. Yousif, S. Hossain and J. P. Müller, ITSC 2023. The external planner evaluation plots recorded cyclist and pedestrian tracks alongside model candidates using CTV data under CC BY 4.0. [Trajectory comparison](benchmark/planner-only/ctv/avoidance-audit/trajectories.pdf) · [Dataset](https://www.ifi-mec.tu-clausthal.de/research/current-research-projects/ctv-dataset) · [License](https://creativecommons.org/licenses/by/4.0/)
