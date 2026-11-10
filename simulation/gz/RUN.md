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
with MuJoCo into `ThirdParty/gazebo/ws/` (sources pinned in `ThirdParty/gazebo/kura.repos`,
our patches in `ThirdParty/gazebo/patches/`; mounted at `/opt/gz_ws` in the containers).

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
| Gazebo source in `ThirdParty/gazebo/ws/src/` | `simulation/gz/build_gz.sh` (only changed files recompile); keep the change as a patch: `git -C ThirdParty/gazebo/ws/src/<repo> diff > ThirdParty/gazebo/patches/<repo>-<topic>.patch` |
| One Gazebo package | `simulation/gz/build_gz.sh --packages-select gz-physics` |
| `simulation/gz/docker/Dockerfile` | `simulation/gz/build_gz.sh image` |

## Physics settings

`run.sh` turns on MuJoCo's noslip solver (`GZ_MUJOCO_NOSLIP_ITERATIONS=10`, via
the local patch in `ThirdParty/gazebo/patches/`); without it, grasped objects creep out of the
grip. To compare, run with `GZ_MUJOCO_NOSLIP_ITERATIONS=0`.
