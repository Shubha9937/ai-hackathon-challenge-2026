"""Safe AST-based mathematical expression evaluator for Challenge 6.

Evaluates arithmetic expressions strictly via Python's AST without calling eval() or exec().
Supports +, -, *, /, //, %, **, unary +/-, parentheses, and safe numeric functions (round, abs, min, max).
"""

import ast
import operator
from typing import Any, Callable, Dict, Union

Number = Union[int, float]

BINARY_OPS: Dict[type, Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

UNARY_OPS: Dict[type, Callable[[Number], Number]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

SAFE_FUNCS: Dict[str, Callable[..., Number]] = {
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
}

MAX_EXPONENT = 1000
MAX_EXPR_LENGTH = 500


class SafeCalculationError(ValueError):
    """Raised when an expression is unsafe, malformed, or mathematically invalid."""
    pass


def _eval_node(node: ast.AST) -> Number:
    """Recursively evaluate a whitelisted AST node."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise SafeCalculationError(f"Unsupported literal type: {type(node.value).__name__}")

    if isinstance(node, ast.BinOp):
        op_fn = BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise SafeCalculationError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)

        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise SafeCalculationError("Division by zero is not allowed.")
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise SafeCalculationError(f"Exponent {right} exceeds safe limit ({MAX_EXPONENT}).")

        return op_fn(left, right)

    if isinstance(node, ast.UnaryOp):
        op_fn = UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise SafeCalculationError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_node(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_FUNCS:
            func_name = getattr(node.func, "id", type(node.func).__name__)
            raise SafeCalculationError(f"Function '{func_name}' is not allowed. Allowed: {sorted(SAFE_FUNCS)}")
        if node.keywords:
            raise SafeCalculationError("Keyword arguments are not supported in calculator functions.")
        args = [_eval_node(arg) for arg in node.args]
        if not args:
            raise SafeCalculationError(f"Function '{node.func.id}' requires at least one argument.")
        return SAFE_FUNCS[node.func.id](*args)

    raise SafeCalculationError(f"Disallowed expression construct: {type(node).__name__}")


def safe_evaluate(expression: str) -> Number:
    """Safely parse and evaluate an arithmetic expression string."""
    if not isinstance(expression, str) or not expression.strip():
        raise SafeCalculationError("Expression must be a non-empty string.")
    if len(expression) > MAX_EXPR_LENGTH:
        raise SafeCalculationError(f"Expression exceeds maximum length of {MAX_EXPR_LENGTH} characters.")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as err:
        raise SafeCalculationError(f"Invalid arithmetic syntax: {err.msg}") from err

    result = _eval_node(tree)
    if isinstance(result, complex):
        raise SafeCalculationError("Complex numbers are not supported.")
    return result
