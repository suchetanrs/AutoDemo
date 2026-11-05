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

Video: `output/can_on_plate.mp4`. Gazebo log and PASS/FAIL summary:
`output/can_on_plate/gz_sim.log`, `output/can_on_plate/summary.txt` (exit code 0 = PASS).

Kitchen and mobile Panda modes are archived (`../archive/gz_mujoco_demo/README.md`).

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
