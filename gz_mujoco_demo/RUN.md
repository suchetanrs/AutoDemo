# How to run

All commands are run from `gz_mujoco_demo/`.

## Prerequisites (one time)

- Docker with the NVIDIA runtime (`nvidia-ctk` installed)
- An X11 or XWayland display for the GUI

## 1. Build (first time ~10 min)

```bash
./build_gz.sh
```

This builds the dependency image if it's missing, then compiles Gazebo Kura
with MuJoCo into `gz_ws/`.

## 2. Run the demo

```bash
./run.sh            # Gazebo GUI + video
./run.sh headless   # no GUI, video only
./run.sh shell      # bash inside the container
```

Video: `output/can_on_plate.mp4`. Gazebo log: `output/gz_sim.log`.

## Kitchen scenes

ReplicaCAD download, asset build and every kitchen mode (`kitchen`,
`kitchen_test`, `kitchen_robot[_test]`, `skill <name>`, `episode <fridge|drawer>`),
with outputs, wall times and exit codes: root `README.md`, "Running the kitchen
scenes". In short, once `assets/replicacad/` is downloaded:

```bash
./run.sh kitchen_test               # scene check, headless (./run.sh kitchen: with GUI)
./run.sh episode fridge headless    # fridge episode, video output/episode_fridge.mp4
```

Each kitchen run writes `summary.txt` (PASS/FAIL per check) and `gz_sim.log` to
its own folder (`output/kitchen/`, `output/kitchen_robot/`, `output/skill_<name>/`,
`output/episode_<name>/`); exit code 0 = all checks pass.

## 3. After changing things

| You changed | Run |
|---|---|
| `scripts/`, `worlds/`, `models/` | `./run.sh` (no build needed) |
| Gazebo source in `gz_ws/src/` | `./build_gz.sh` (only changed files recompile) |
| One Gazebo package | `./build_gz.sh --packages-select gz-physics` |
| `docker/Dockerfile` | `./build_gz.sh image` |

## Plan the motion without Gazebo

```bash
python3 scripts/panda_plan.py
```

## Physics settings

`run.sh` turns on MuJoCo's noslip solver (`GZ_MUJOCO_NOSLIP_ITERATIONS=10`, via
the local patch in `docker/patches/`); without it, the can creeps out of the
grip. To compare, run `GZ_MUJOCO_NOSLIP_ITERATIONS=0 ./run.sh headless`.
