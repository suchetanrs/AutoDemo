# How to run

All commands are run from the repo root (AutoDemo/).

## Prerequisites (one time)

- Docker with the NVIDIA runtime (`nvidia-ctk` installed)
- An X11 or XWayland display for the GUI

## 1. Build (first time ~10 min)

```bash
simulation/gz/build_gz.sh
```

This builds the dependency image if it's missing, then compiles Gazebo Kura
with MuJoCo into `simulation/gz/gz_ws/`.

## 2. Run

```bash
./run.sh rig        # rig sim test (headless), PASS/FAIL + frames in output/piperx_rig/
./run.sh shell      # bash inside the container
./run.sh            # list every mode
```

## 3. After changing things

| You changed | Run |
|---|---|
| `simulation/`, `execution/`, ... (Python) | nothing (no build needed) |
| Gazebo source in `simulation/gz/gz_ws/src/` | `simulation/gz/build_gz.sh` (only changed files recompile) |
| One Gazebo package | `simulation/gz/build_gz.sh --packages-select gz-physics` |
| `simulation/gz/docker/Dockerfile` | `simulation/gz/build_gz.sh image` |

## Physics settings

`run.sh` turns on MuJoCo's noslip solver (`GZ_MUJOCO_NOSLIP_ITERATIONS=10`, via
the local patch in `simulation/gz/docker/patches/`); without it, grasped objects creep out of the
grip. To compare, run with `GZ_MUJOCO_NOSLIP_ITERATIONS=0`.
