"""Scores a candidate cart.py without running arbitrary code.

Only simple arithmetic functions are accepted (no imports, calls, loops or
attribute access), so model output is safe to evaluate without Docker.
"""
import ast

ALLOWED = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
    ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Name, ast.Load, ast.Store,
    ast.Constant, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
    ast.FloorDiv, ast.USub,
)
CASES = [(2, 3), (10, 0), (0, 7), (5, 5), (2.5, 4), (7, 1), (13, 11)]


def load(code: str):
    """Return calculateTotal, or None if the code is invalid or not allowed."""
    if len(code) > 2000:
        return None
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if not isinstance(node, ALLOWED):
                return None
            if isinstance(node, ast.FunctionDef) and (
                node.decorator_list or node.args.defaults or node.args.kw_defaults
            ):
                return None
            if isinstance(node, ast.Name) and node.id.startswith("__"):
                return None
            # Type hints such as `price: float` are evaluated, so keep them to names.
            for hint in (getattr(node, "annotation", None), getattr(node, "returns", None)):
                if hint is not None and not isinstance(hint, ast.Name):
                    return None
        space = {"__builtins__": {}, "int": int, "float": float}
        exec(compile(tree, "cart.py", "exec"), space)
        return space.get("calculateTotal")
    except Exception:
        return None


def passes(code: str) -> bool:
    fn = load(code)
    if fn is None:
        return False
    try:
        return all(fn(p, q) == p * q for p, q in CASES)
    except Exception:
        return False


def score(code: str) -> float:
    """1.0 = all tests pass, 0.1 = valid function but wrong, 0.0 = unusable."""
    if passes(code):
        return 1.0
    return 0.1 if load(code) else 0.0
