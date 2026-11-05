"""Task S: callable robot skills in a registry (see tasks/skills/README.md).

    from skills import registry, SkillContext
    ctx = SkillContext()
    registry.call("describe_scene", {}, ctx)
"""
from . import registry  # noqa: F401
from . import library  # noqa: F401  (registers the skills)
from .context import SkillContext  # noqa: F401
