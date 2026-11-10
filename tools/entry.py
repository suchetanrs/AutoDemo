"""Entry point of the pipeline: picks the hardware backend and runs one command with it.

  python3 -m tools.entry [--backend sim|real] loop    --out DIR [--order cup,bowl,plate]   (execution/table_clean_loop.py)
  python3 -m tools.entry [--backend sim|real] skill   list | specs | tools | call NAME ... | end   (tasks/skills/cli.py)
  python3 -m tools.entry [--backend sim|real] planner [--backend mock|claude] [--out DIR] ...    (tasks/planner/run.py)
  python3 -m tools.entry [--backend sim|real] vials   --out DIR [--vial next] [--dish next]   (execution/vial_task.py)

--backend (before the command; default $AUTODEMO_BACKEND or sim): sim = simulation/backends.py (ROS 2 client of the
sim's rig interface), real = real_rig/backends.py (DDS to the rig); it also picks the MoveIt motion profile ($PIPERX_PROFILE). --no-unpause anywhere: another process unpauses the sim world
(system_tests/sim_test.py starts the MP4 first). perception/, planning/, execution/ and tasks/ never import a backend themselves.
"""
import os
import sys


def backends(name, unpause=True):
    """-> (CameraSource, RobotExecutor); both connect lazily (on first use)."""
    if name == "sim":
        from simulation.backends import make
        return make(unpause=unpause)
    if name == "real":
        from real_rig.backends import make
        return make()
    raise ValueError(f"unknown backend {name!r} (sim | real)")


def main(argv):
    backend = os.environ.get("AUTODEMO_BACKEND", "sim")
    if len(argv) >= 2 and argv[0] == "--backend":
        backend, argv = argv[1], argv[2:]
    if not argv or argv[0] not in ("loop", "skill", "planner", "vials"):
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    os.environ.setdefault("PIPERX_PROFILE", backend)        # MoveIt motion profile (planning/config/profiles.yaml)
    camera, robot = backends(backend, unpause="--no-unpause" not in rest)
    if cmd == "loop":
        from execution.table_clean_loop import main as run
    elif cmd == "vials":
        from execution.vial_task import main as run
    elif cmd == "skill":
        from tasks.skills.cli import main as run
    else:
        from tasks.planner.run import main as run
    return run(rest, camera, robot)


if __name__ == "__main__":
    try:
        rc = main(sys.argv[1:])
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        rc = 2
    sys.stdout.flush()
    os._exit(rc)        # rclpy / MoveItPy teardown can hang
