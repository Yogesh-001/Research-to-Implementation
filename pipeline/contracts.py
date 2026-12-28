"""Structural stage contracts. Passing them is not mathematical validation."""

import ast
import json
import keyword


class StageError(RuntimeError):
    def __init__(self, stage, reason):
        self.stage = stage
        super().__init__(f"{stage}: {reason}")


def request_error(stage, exc):
    # Do not leak credentials, request bodies or headers in user-facing errors.
    status = getattr(exc, "status_code", None)
    detail = type(exc).__name__
    if isinstance(status, int):
        detail += f" (HTTP {status})"
        if status == 429:
            detail += "; rate limited; check quota before resuming"
        elif status in (500, 502, 503, 504):
            detail += "; provider unavailable; resume when service recovers"
    return StageError(stage, f"request or dependency failed: {detail}")


def json_object(raw, stage):
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        raise StageError(stage, "response is not valid JSON") from None
    if not isinstance(value, dict):
        raise StageError(stage, "expected a JSON object")
    return value


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def require_specs(specs):
    stage = "Research Analyst"
    if not isinstance(specs, dict) or not _text(specs.get("model_name")) or not _text(specs.get("summary")):
        raise StageError(stage, "missing model name or summary")
    components = specs.get("architectural_components")
    if not isinstance(components, list) or not components:
        raise StageError(stage, "no architectural components")
    for item in components:
        if not isinstance(item, dict) or not _text(item.get("name")) or not _text(item.get("description")):
            raise StageError(stage, "component missing name or description")
    if not isinstance(specs.get("mathematical_formulations"), list):
        raise StageError(stage, "missing mathematical formulations list")
    return specs


def require_blueprint(blueprint):
    stage = "Software Architect"
    if not isinstance(blueprint, dict) or not _text(blueprint.get("model_name")):
        raise StageError(stage, "missing model name")
    classes = blueprint.get("classes")
    if not isinstance(classes, list) or not classes:
        raise StageError(stage, "no classes in blueprint")
    names = set()
    for item in classes:
        name = item.get("name") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name) or name in names:
            raise StageError(stage, "invalid or duplicate class name")
        names.add(name)
        for field in ("constructor_signature", "forward_signature", "forward_logic"):
            if not _text(item.get(field)):
                raise StageError(stage, f"class missing {field}")
    return blueprint


def require_code(code, blueprint=None):
    stage = "Code Engineer"
    if not _text(code):
        raise StageError(stage, "empty implementation")
    try:
        tree = ast.parse(code)
        compile(tree, "<candidate>", "exec")  # Compile only; never execute.
    except (SyntaxError, ValueError, RecursionError):
        raise StageError(stage, "invalid Python source") from None
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    if not classes:
        raise StageError(stage, "no top-level implementation classes")
    if blueprint is not None:
        expected = {item["name"] for item in require_blueprint(blueprint)["classes"]}
        if not expected.issubset(classes):
            raise StageError(stage, "missing classes declared in blueprint")
    return code

