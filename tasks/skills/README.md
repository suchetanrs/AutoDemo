# Skills (task S)

The closed loop of task 7 split into named, callable skills in a registry, so a task planner (later an LLM
through tool calls) decides the order and calls them one by one. Same rules as task 7: no sim ground truth in
any skill (the skills run in the MoveIt image, which has no Gazebo bindings; `tools/tests/check_no_gt.py` checks
the code). The task 7 scorer is the only GT reader, at the end of a scored episode (`test-e2e` / `test-full`).

| Skill | Kind | Parameters | Does |
|---|---|---|---|
| `describe_scene` | perception | none | capture + perceive (no motion): plate / bowl / cup / bin detected?, pose (x, y, z, yaw_deg), size, detection score, pose confidence, location (`table` / `bin`), `on_top_of` / `supports`, `pickable_now`; `relations` list (e.g. `cup on_top_of plate`) |
| `pick_bowl_place_in_tub` | action | `max_attempts` (1-5, default 3) | perceive -> grasp + drop plan -> pick -> dump in the tub -> home -> re-perceive; retries a failed attempt |
| `pick_plate_place_in_tub` | action | same | same for the plate (refuses with `object_blocked` while something stands on it) |
| `pick_cup_place_in_tub` | action | same | same for the red cup, on the table or standing on the plate |
| `go_home` | action | none | MoveIt to the home pose, gripper closed |

Every call returns a JSON object with at least `skill`, `success`, `failure_code` (null on success),
`message` and `timings.wall_s`. Pick skills add `object`, `attempts`, `retries`, `attempt_outcomes`,
`postcondition` {`checked`, `holds`, `object_on_table`, `object_in_bin` (null = not detected any more),
`object_detected`}, `initial_pose`, `blocked_by`, `timings` {`wall_s`, `sim_s`, `phases` (mean s per loop step)},
`trace_dir` (captures, masks, `trace.json`, `loop_summary.json`, `skill_result.json`).
Failure codes (`registry.FAILURE_CODES`): `not_detected`, `bin_not_detected`, `object_blocked`,
`no_feasible_grasp`, `no_motion_plan`, `grasp_failed`, `object_dropped`, `drop_failed`, `perception_error`,
`execution_error`, plus `invalid_arguments` / `unknown_skill` from the registry. A pick of an object already
in the tub succeeds without moving ("already in the tub"): calls are idempotent.

## Use

```bash
./run.sh skill-sim cup_on_plate        # terminal 1: sim + bridge + perception service (layouts: nominal,
                                       #   cup_only, cup_on_plate; SKILL_JITTER=<seed>); Ctrl-C stops everything
./run.sh skill list                    # terminal 2
./run.sh skill tools                   # LLM tool definitions (JSON)
./run.sh skill specs                   # full specs: parameters, returns, pre/postconditions, failure codes
./run.sh skill call describe_scene
./run.sh skill call pick_cup_place_in_tub '{"max_attempts": 2}'
./run.sh test-e2e                      # scored episode: the planner calls the skills, then the task 7 scorer
python3 -m tools.tests.test_registry        # unit check, host, no sim (from )
```

From Python (MoveIt image, next to a running sim + bridge + perception service):

```python
from skills import registry, SkillContext
ctx = SkillContext()                         # lazily: bridge client, then MoveIt only for action skills
scene = registry.call("describe_scene", {}, ctx)
res = registry.call("pick_cup_place_in_tub", {"max_attempts": 2}, ctx)
tools = registry.tools()                     # -> Anthropic Messages API `tools=[...]`
```

## Design

- `tasks/skills/registry.py` (stdlib only): `Skill` = name, description, `fn(ctx, **args) -> dict`, JSON-schema
  `parameters` and `returns`, `preconditions`, `postconditions`, `failure_codes`, `kind`. `Registry.register`
  (schema-checked, unique names) / `list` / `get` / `call` / `tools`; a module-level default registry and an
  `@skill(...)` decorator. `call` validates the arguments against the schema, fills defaults, times the call and
  turns every exception into a failure result, so a tool call always gets an answer.
  `Skill.tool()` is the LLM tool definition: `{name, description, input_schema}` (Anthropic format; OpenAI
  function tools take the same three fields). Pre/postconditions, failure codes and the result fields are
  appended to the description because the tool format has no slot for them; `Skill.spec()` keeps them structured.
- `tasks/skills/library.py`: the skills. `pick_<obj>_place_in_tub` = `execution/table_clean_loop.Loop.run(order=[obj])`,
  the task 7 loop itself (no forked logic): capture -> perceive -> skip if not on the table / blocked ->
  MoveIt plans the pick (generated grasps via `planning/grasps/candidates.py`, drop candidates from `pick_planner`) -> MoveIt trajectories only -> re-capture until the object is off the table or the
  attempts are used up (task 7b rules: no identical retries on an unchanged scene). The loop summary (verdict,
  attempts, last outcome, first / last perception) is mapped to the result. `./run.sh table-clean` uses the same
  `Loop.run` with the full order (`cup,bowl,plate`).
- `tasks/skills/context.py`: `SkillContext` holds one bridge client (UDP state port: one per process) and, only when an
  action skill needs it, one `Loop` (MoveItPy). Each call writes to `<out_root>/<NN>_<skill>/`.
- Perception (step 1, `perception/README.md`): the cup is an objects.yaml entry like any other object (prompt
  `red plastic cup`); `on_top_of` comes from the posed meshes (`perception/pose/relations.py`: A's centre over B's
  footprint, A's lowest vertex between B's base - 5 mm and B's top + 2 cm, A the smaller object). Objects already in
  the bin get no relations.
- Preconditions are checked from perception inside the skill (`object_blocked` when perception says something
  stands on the object, `not_detected`, `bin_not_detected`); postconditions are the re-capture after the attempt.
