# ThirdParty

Third-party code the project builds from source or vendors, one folder per module, each with a `MANIFEST`
(upstream, pin, licence, how fetched/built, patches, where used) and our changes as `patches/*.patch`.
Build-time sources are not vendored: they are fetched at a pinned commit into a git-ignored folder inside the module
(`gazebo/ws/src`, `<module>/src`) and our patches are applied with `git apply`:
`ThirdParty/fetch.sh all|<module>...` for `foundationpose`, `nvdiffrast`, `pytorch3d`, `graspgenx`, `ros_gz` (reads `upstream:`, `pin:`,
`extra:` from the MANIFEST; idempotent), `simulation/gz/build_gz.sh` for `gazebo`. New patch: edit `<module>/src`, then
`git -C ThirdParty/<module>/src diff > ThirdParty/<module>/patches/<topic>.patch` (fetch.sh applies `patches/*.patch`).
No local edits were found in any of these clones (laptop + tokyo04 checkouts and the pose image's /opt/FoundationPose,
2026-11-10), so only `gazebo/` and `ros_gz/` (built against the unreleased Kura) have patches.

| Module | Upstream | Pin | Licence | Fetched / built | Patches | Used by |
|---|---|---|---|---|---|---|
| [`gazebo/`](gazebo/MANIFEST) Gazebo Kura (15 repos) | github.com/gazebosim/* | `gazebo/kura.repos` (one SHA per repo, 2026-11-01; gz-physics ea3f8b83, gz-sim dad15e23) | Apache-2.0 | `simulation/gz/build_gz.sh`: `vcs import` into `gazebo/ws/src` (git-ignored), colcon build in the `gz-kura-mujoco` image (`simulation/gz/docker/Dockerfile`); `gazebo/ws` mounted at `/opt/gz_ws` | 3: `gz-physics-mujoco-arena-memory`, `gz-physics-mujoco-solver-options`, `gz-sim-video-recorder-skip-dropped-frames` (applied idempotently by `build_gz.sh`) | every sim container (`tools/run.sh`) |
| [`ros_gz/`](ros_gz/MANIFEST) ros_gz (ros_gz_interfaces + ros_gz_bridge) | github.com/gazebosim/ros_gz (branch jazzy) | 5cd65215 | Apache-2.0 | `fetch.sh` -> `ros_gz/src`; `simulation/gz/build_gz.sh ros_gz`: colcon build against Kura (`gazebo/ws/install`) + ROS 2 Jazzy in `gz-kura-mujoco:build` into `ros_gz/ws` (git-ignored), mounted at `/opt/ros_gz_ws` | 1: `ros_gz_bridge-kura-no-vendor` (no gz_*_vendor packages: they pin Harmonic on Jazzy) | the sim container's ROS 2 bridge (`simulation/ros/bridge.yaml`) |
| [`agx_arm_urdf/`](agx_arm_urdf/MANIFEST) AgileX PiperX meshes | github.com/agilexrobotics/agx_arm_urdf | f6642ce0 (via rig repo tf_publisher @ 1d755a0) | MIT (`agx_arm_urdf/LICENSE`) | vendored in git (12 MB): `piper_x/meshes/*.stl`, byte-identical to upstream | none | `planning/piperx_kin.py` `mesh_path()` -> MoveIt config, grasps gripper model, `simulation/rig/gen_piperx_rig.py` |
| [`foundationpose/`](foundationpose/MANIFEST) FoundationPose | github.com/NVlabs/FoundationPose | a1b694b8 | NVIDIA Source Code License (non-commercial) | `fetch.sh` -> `foundationpose/src`; `perception/docker/Dockerfile.pose` copies it to /opt/FoundationPose and builds `mycpp` (`./run.sh pose-build` runs the fetch) | none | `perception/pose/estimator.py` |
| [`nvdiffrast/`](nvdiffrast/MANIFEST) nvdiffrast 0.4.0 | github.com/NVlabs/nvdiffrast | 253ac4fc | Nvidia Source Code License (1-Way Commercial) | `fetch.sh` -> `nvdiffrast/src`; `pip install` from it in `Dockerfile.pose` (bind mount) | none | FoundationPose |
| [`pytorch3d/`](pytorch3d/MANIFEST) PyTorch3D 0.7.9 (CPU build) | github.com/facebookresearch/pytorch3d | 33824be3 | BSD-3-Clause | `fetch.sh` -> `pytorch3d/src`; `pip install` from it in `Dockerfile.pose` (bind mount) | none | FoundationPose |
| [`graspgenx/`](graspgenx/MANIFEST) GraspGen-X | github.com/NVlabs/GraspGenX (+ HF GraspGenXModel 7c834043, gripper_descriptions 19a03c00) | 44eb1d77 | Apache-2.0 (checkpoints: NVIDIA Open Model License; gripper_descriptions: MIT) | `fetch.sh` -> `graspgenx/src` (+ `src/ext/` checkpoints via git-lfs, gripper_descriptions pointers only); uv venv `src/.venv` (recipe in the MANIFEST), tokyo04 | none | `planning/grasps/graspgenx_generate.py` (offline) |

Removed: `franka_description` (frankaemika, 7aeeddc4) was cloned into the gz image but never used; dropped 2026-11-10.

## Package installs (not in ThirdParty/, stay as installs)

| What | Pin | Where it is installed |
|---|---|---|
| MuJoCo 3.11.0 | google-deepmind/mujoco b85fdca5 | fetched + built by gz-physics' own CMake (`third_party/mujoco_vendor`) into `gazebo/ws/build/gz-physics`; not patched |
| ROS 2 Jazzy (ros-base, control_msgs, CycloneDDS), Gazebo build deps (DART, OGRE-Next, Zenoh, Qt, ...), coacd 1.0.14, trimesh 4.11.5 | apt (`ros:jazzy-ros-base` = Ubuntu 24.04 + OSRF repo), pip | `simulation/gz/docker/Dockerfile` (`gz-kura-mujoco:build` compiles, `gz-kura-mujoco:latest` runs) |
| ROS 2 Jazzy, MoveIt 2 (moveit_py, OMPL, Pilz), pick_ik, xacro | apt `ros-jazzy-*` | `planning/docker/Dockerfile` (image `piperx-moveit-jazzy`) |
| torch 2.7.1 cu128, transformers, open3d, trimesh, warp-lang 1.8.1, rerun-sdk 0.24.1, ... | PyPI pins | `perception/docker/Dockerfile.pose` + `perception/docker/requirements.txt` (image `autodemo-perception-pose`) |
| Offline grasp tools (trimesh, python-fcl, rtree, ...) | PyPI | `planning/grasps/requirements.txt` |
| G-DINO base, SAM2.1 large, SigLIP so400m | HF revs 12bdfa31, 665f8e2a, 9fdffc58 | transformers `from_pretrained`, cached in `perception/.cache` (git-ignored) |
| FoundationPose weights (refiner 2023-10-28, scorer 2024-01-11) | Google Drive (gdown) | `perception/.cache/foundationpose` (git-ignored), mounted at /opt/FoundationPose/weights |
