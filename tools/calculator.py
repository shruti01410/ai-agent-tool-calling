"""
Safe mathematical calculator using Python's Abstract Syntax Tree (ast).
Avoids eval() entirely to prevent arbitrary code execution vulnerabilities.
"""

import ast
import math
import operator
from typing import Any, Dict

# Whitelisted binary operators
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Whitelisted mathematical functions
SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": round,
    "ceil": math.ceil,
    "floor": math.floor,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
}

# Whitelisted mathematical constants
SAFE_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _eval_node(node: ast.AST) -> Any:
    """Recursively evaluates an AST node in a safe, sandboxed environment."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    # Numbers / Constants (Python 3.8+)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    # Binary Operations (e.g., a + b, x * y, 2 ** 8)
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)

        # Guard against massive exponentiation DoS
        if op_type is ast.Pow:
            if isinstance(right, (int, float)) and right > 1000:
                raise ValueError("Exponent too large (maximum allowed exponent is 1000).")

        # Catch division / modulo by zero
        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ZeroDivisionError("Division or modulo by zero.")

        return SAFE_OPERATORS[op_type](left, right)

    # Unary Operations (e.g., -5, +3)
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        operand = _eval_node(node.operand)
        return SAFE_OPERATORS[op_type](operand)

    # Function calls (e.g., sqrt(16), round(3.14159, 2))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only standard function names are permitted.")
        func_name = node.func.id.lower()
        if func_name not in SAFE_FUNCTIONS:
            raise ValueError(
                f"Unknown or unauthorized function '{func_name}'. "
                f"Allowed functions: {', '.join(sorted(SAFE_FUNCTIONS.keys()))}"
            )
        args = [_eval_node(arg) for arg in node.args]
        return SAFE_FUNCTIONS[func_name](*args)

    # Named Constants (e.g., pi, e)
    if isinstance(node, ast.Name):
        var_name = node.id.lower()
        if var_name in SAFE_CONSTANTS:
            return SAFE_CONSTANTS[var_name]
        raise ValueError(
            f"Unknown identifier '{node.id}'. "
            f"Allowed constants: {', '.join(sorted(SAFE_CONSTANTS.keys()))}"
        )

    raise ValueError(f"Unsupported syntax expression: {type(node).__name__}")


def calculate(expression: str) -> Dict[str, Any]:
    """
    Safely calculates mathematical expressions without using eval().

    Args:
        expression: Mathematical string expression (e.g., '0.18 * 4250', '(100 + 20) / 4', 'sqrt(144)').

    Returns:
        Dict with status, expression, and computed result or error message.
    """
    if not expression or not expression.strip():
        return {
            "status": "error",
            "expression": expression,
            "error": "Expression cannot be empty.",
        }

    clean_expr = expression.strip()

    # Preprocess common variations: replace '^' with '**' for exponentiation
    clean_expr = clean_expr.replace("^", "**")

    try:
        parsed_ast = ast.parse(clean_expr, mode="eval")
        result = _eval_node(parsed_ast)

        # Convert float to int if result has no fractional part
        if isinstance(result, float) and result.is_integer():
            formatted_result = int(result)
        elif isinstance(result, float):
            formatted_result = round(result, 6)
        else:
            formatted_result = result

        return {
            "status": "success",
            "expression": expression,
            "result": formatted_result,
        }
    except ZeroDivisionError:
        return {
            "status": "error",
            "expression": expression,
            "error": "Division by zero is undefined.",
        }
    except OverflowError:
        return {
            "status": "error",
            "expression": expression,
            "error": "Result exceeds numerical limits (overflow).",
        }
    except SyntaxError:
        return {
            "status": "error",
            "expression": expression,
            "error": f"Invalid mathematical syntax in '{expression}'.",
        }
    except Exception as e:
        return {
            "status": "error",
            "expression": expression,
            "error": str(e),
        }
