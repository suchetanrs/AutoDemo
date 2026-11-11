# Planner (task P)

**BROKEN (2026-11-11):** the skill registry it called (`tasks/skills/`) was removed; skills are `execution/skills/`
now (granular, not LLM tools). `run.py` still imports the old registry; `test_mock` runs the agent loop + mock on a
fake world with inline tool names. `./run.sh skill-sim` is gone.

An LLM-style task planner that clears the table by calling the skills of `skills/` one at a time
(call -> execute skill -> call -> ...). The loop is a plain Anthropic Messages tool-use loop; the "model" is
a deterministic mock today and Claude later, with no other change.

```bash
python3 -m tools.tests.test_mock                  # offline: agent loop + mock vs a fake world (8 cases), host
./run.sh skill-sim cup_on_plate               # terminal 1: sim + perception node
./run.sh planner                              # terminal 2: one episode with the mock -> output/planner/
./run.sh planner --backend claude             # real Claude (needs `pip install anthropic` in the MoveIt image
                                              #   and SDK credentials, e.g. ANTHROPIC_API_KEY; not tested here)
./run.sh test-e2e                            # one scored cup_on_plate episode; test-full: 8 scenes, resumable
```

## Design

- `agent.py` `run_agent(model, tools, execute)`: messages start with the goal ("Clear the table: put every
  object into the tub."); each turn calls `model.create(system, tools, messages)`, appends the assistant
  content, runs every `tool_use` through `registry.call` and appends the `tool_result` blocks (the skill's
  result JSON). Stops on a turn without tool calls (the final report). The full transcript (system, tools,
  messages, per-turn timings, raw skill results) is rewritten to `transcript.json` after every turn.
- `prompts.py`: system prompt (rules: describe first and after every pick, stacked objects first, never pick a
  supporter, one retry per object, object_blocked -> blocker first, when to stop) and the goal.
- `mock_model.py` `MockPlannerModel`: reads only `messages` (its imports are `json` and `math`; the report
  checks this). Ordering key, smallest first: (stands on something ? 0 : 1), (ever supported something ? 1 : 0),
  footprint `size_m[0] * size_m[1]`, distance to the tub, name. Smaller first because the small, deep objects
  then lie under the large flat plate in the tub; nearer the tub as the tie-break. In the nominal scene this
  gives bowl (0.048 m2) -> plate (0.050 m2), the order of task 7; with the cup on the plate: cup -> bowl -> plate.
  Give up on an object after two failed pick calls (object_blocked does not count), describe_scene failures are
  retried twice.
- `claude_model.py` `ClaudeModel`: same `create()` via `anthropic.Anthropic().beta.messages.create`
  (`claude-opus-5-5`, adaptive thinking, effort `PLANNER_CLAUDE_EFFORT` (medium), server-side refusal fallback);
  content blocks are returned as dicts and sent back unchanged. Credentials come from the SDK (never in code).
- `run.py`: one process per episode with one `SkillContext` (one robot backend client, one MoveIt); writes
  `transcript.json`, `planner_summary.json`, `skills/<NN>_<skill>/`, then sends LOOP_END for the scorer.
- `report.py`: the test-e2e / test-full verdict per episode (scorer, stop, order, gt/ captures) and the summary.
