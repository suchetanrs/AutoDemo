"""Task P: LLM-style task planner over the skill registry (see planner/README.md).

    from planner.agent import run_agent
    from planner.mock_model import MockPlannerModel
The agent loop speaks the Anthropic Messages format (tools, tool_use / tool_result blocks); the model behind
it is swappable: MockPlannerModel (deterministic, offline) or ClaudeModel (planner/claude_model.py).
"""
