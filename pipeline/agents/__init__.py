"""Agent exports; import optional runtime dependencies only when needed."""

from importlib import import_module

_EXPORTS = {
    "ResearchAnalystAgent": "research_analyst",
    "SpecificationReviewerAgent": "specification_reviewer",
    "SoftwareArchitectAgent": "software_architect",
    "CodeEngineerAgent": "code_engineer",
    "ValidationCriticAgent": "validation_critic",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
