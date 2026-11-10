#!/usr/bin/env python3
"""Static check: arm motion is MoveIt only (task B). No custom IK, interpolation, clearance or waypoint code outside
MoveIt in the pipeline (execution/, planning/, tasks/, perception/, real_rig/, simulation/), and no piperx_ik.

  python3 tools/tests/check_moveit_only.py        exit 0 = PASS

Rules (comments and docstrings are ignored):
  1. no planning/piperx_ik.py and no reference to piperx_ik anywhere;
  2. no definitions of hand-rolled motion helpers (IK solvers, Cartesian / joint path generators, min-jerk / retiming,
     point-vs-box clearance or path checks, waypoint / lift / drop searches with their own IK);
  3. no quintic (min-jerk) or smoothstep time-scaling polynomials;
  4. MoveIt's IK (set_from_ik) is called only in planning/server/motion.py; trajectories reach the rig only from the
     planning node (planning/server/: rig.execute of a MoveIt plan), never from task code (no robot.execute
     elsewhere in the pipeline), i.e. only MoveIt trajectories are executed;
  5. no np.interp / linspace resampling of joint trajectories, except the sim backend's tracking-error measurement
     against a MoveIt trajectory (simulation/backends.py, never sent) and the in-sim controller's playback (simulation/rig/).
Allowed: real_rig/executor.py's desired() = expected position for the tracking monitor (linear between MoveIt's
waypoints, never sent); real_rig/tests/ stimuli; tools/ (tests drive the sim directly).
"""
import io
import os
import re
import sys
import tokenize

ROOT = os.environ.get("CHECK_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIRS = ("execution", "planning", "tasks", "perception", "real_rig", "simulation")
SKIP = ("real_rig/tests/",)
FORBIDDEN_DEFS = re.compile(
    r"^\s*def\s+(ik|ik_multi|ik_batch|_ik|solve_ik|numeric_ik|cartesian_path|cart|cart_batch|joint_path|joint_move|"
    r"line_move|min_jerk|mj|minjerk|retime|smoothstep|lift_plan|lift_path|path_problems|carry_problems|bin_clearance|"
    r"in_bin_box|arm_points|grid_clearance|box_dist|wall_dist|bowl_clear|find_drop|_search_drop|scripted|exec_tq)\s*\(",
    re.M)
POLY = re.compile(r"10\s*\*[^\n]{0,40}\*\*\s*3\s*-\s*15\s*\*|3\s*\*[^\n]{0,20}\*\*\s*2\s*-\s*2\s*\*[^\n]{0,20}\*\*\s*3")
INTERP_OK = ("simulation/backends.py", "simulation/rig/")
MOTION = "planning/server/motion.py"            # the wrapper around MoveIt's IK / planning
EXECUTORS = ("planning/server/", "real_rig/")   # planning node + the real rig's own executor (its backend)


def code_only(src):
    """Source with comments and docstrings (string statements) blanked, line structure kept."""
    keep = [list(ln) for ln in src.splitlines(keepends=True)]
    prev = tokenize.NEWLINE
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return src
    for t in toks:
        if t.type == tokenize.COMMENT or (t.type == tokenize.STRING and prev in (tokenize.NEWLINE, tokenize.INDENT,
                                                                                    tokenize.DEDENT)):
            (r0, c0), (r1, c1) = t.start, t.end
            for r in range(r0, r1 + 1):
                for c in range(c0 if r == r0 else 0, c1 if r == r1 else len(keep[r - 1])):
                    if keep[r - 1][c] != "\n":
                        keep[r - 1][c] = " "
        if t.type not in (tokenize.COMMENT, tokenize.NL):
            prev = t.type
    return "".join("".join(k) for k in keep)


def main():
    problems, n = [], 0
    if os.path.exists(os.path.join(ROOT, "planning", "piperx_ik.py")):
        problems.append("planning/piperx_ik.py exists")
    for top in DIRS + ("tools",):
        for root, _, files in os.walk(os.path.join(ROOT, top)):
            for f in files:
                if not f.endswith((".py", ".sh", ".md", ".yaml")):
                    continue
                p = os.path.join(root, f)
                rel = os.path.relpath(p, ROOT)
                if rel.startswith(SKIP) or rel == "tools/tests/check_moveit_only.py":
                    continue
                src = open(p, encoding="utf-8", errors="replace").read()
                if "piperx_ik" in src:
                    problems.append(f"{rel}: mentions piperx_ik")
                if not f.endswith(".py") or top == "tools":
                    continue
                n += 1
                code = code_only(src)
                for m in FORBIDDEN_DEFS.finditer(code):
                    if rel == MOTION and m.group(1) == "ik":
                        continue                    # the wrapper around MoveIt's set_from_ik
                    problems.append(f"{rel}: defines {m.group(1)}() (hand-rolled motion helper)")
                if POLY.search(code):
                    problems.append(f"{rel}: min-jerk / smoothstep polynomial")
                if "set_from_ik" in code and rel != MOTION:
                    problems.append(f"{rel}: calls set_from_ik outside the MoveIt API")
                if re.search(r"\brobot\.execute\(", code) and not rel.startswith(EXECUTORS):
                    problems.append(f"{rel}: sends a trajectory to the robot outside the planning node")
                if re.search(r"np\.interp\(", code) and not rel.startswith(INTERP_OK):
                    problems.append(f"{rel}: np.interp (trajectory resampling) outside the sim transport")
    for p in problems:
        print("FAIL ", p)
    ok = not problems
    print(f"MOVEIT_ONLY_CHECK {'PASS' if ok else 'FAIL'} ({n} pipeline .py files scanned, {len(problems)} problems)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
