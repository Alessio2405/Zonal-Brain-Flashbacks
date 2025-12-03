"""
Local consistency priors / invariants.

This module provides a robust math invariant checker:

- Safe AST-based evaluation for arithmetic expressions (no eval).
- Supports +, -, *, /, //, %, **, parentheses, floats, negatives.
- Extracts candidate expressions from the user query.
- Extracts numeric values from the LLM answer.
- Compares them with configurable tolerance.
- Can either correct the answer or just annotate discrepancies.

Public entrypoints used by the rest of the system:
- try_eval_simple_math(expr: str) -> Optional[float]
- math_invariant_check(user_query: str, llm_answer: str, config: MathInvariantConfig=...) -> str

Internally, you can also reuse:
- safe_eval_math_expression
- extract_math_expressions
- extract_numbers_from_text
- approximately_equal
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Optional, List


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class MathInvariantConfig:
    # Maximum relative/absolute difference allowed to still consider equal
    tol_abs: float = 1e-9
    tol_rel: float = 1e-6
    # If True, we overwrite the model's answer with a corrected result.
    # If False, we keep the model answer and just append a clarification.
    enforce_correction: bool = True
    # Max number of candidate expressions to check from the user query
    max_expressions: int = 3


DEFAULT_MATH_CONFIG = MathInvariantConfig()


# ---------------------------------------------------------------------------
# Safe math evaluation (no eval)
# ---------------------------------------------------------------------------

_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}

_ALLOWED_UNARYOPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


class SafeMathEval(ast.NodeVisitor):
    """
    AST visitor that evaluates arithmetic expressions in a safe subset:
    - Numbers (int, float)
    - Unary +/-
    - Binary ops +, -, *, /, //, %, **
    - Parentheses
    """

    def visit(self, node):  # type: ignore[override]
        if isinstance(node, ast.Expression):
            return self.visit(node.body)
        if isinstance(node, ast.Constant):  # Python 3.8+
            if isinstance(node.value, (int, float)):
                return float(node.value)
            raise ValueError(f"Unsupported constant type: {type(node.value)}")
        if isinstance(node, ast.Num):  # older Python versions
            return float(node.n)
        if isinstance(node, ast.UnaryOp):
            return self._eval_unary(node)
        if isinstance(node, ast.BinOp):
            return self._eval_binop(node)

        raise ValueError(f"Unsupported AST node type: {type(node).__name__}")

    def _eval_unary(self, node: ast.UnaryOp) -> float:
        op_type = type(node.op)
        if op_type not in _ALLOWED_UNARYOPS:
            raise ValueError(f"Unsupported unary op: {op_type}")
        operand = self.visit(node.operand)
        return _ALLOWED_UNARYOPS[op_type](operand)

    def _eval_binop(self, node: ast.BinOp) -> float:
        op_type = type(node.op)
        if op_type not in _ALLOWED_BINOPS:
            raise ValueError(f"Unsupported bin op: {op_type}")
        left = self.visit(node.left)
        right = self.visit(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero in expression")
        return _ALLOWED_BINOPS[op_type](left, right)


def safe_eval_math_expression(expr: str) -> Optional[float]:
    """
    Safely evaluate a math expression using a restricted AST-based evaluator.

    Supported:
      - +, -, *, /, //, %, **
      - Parentheses
      - Unary +/-
      - Ints and floats

    Returns:
      float result or None if parsing/evaluation fails.
    """
    expr = expr.strip()
    if not expr:
        return None

    try:
        node = ast.parse(expr, mode="eval")
        evaluator = SafeMathEval()
        result = evaluator.visit(node)
        return float(result)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Expression & number extraction
# ---------------------------------------------------------------------------

_EXPR_PATTERN = re.compile(r"[0-9\.\s\+\-\*\/\(\)]+")  # rough pattern for arithmetic spans


def extract_math_expressions(text: str, max_expressions: int = 3) -> List[str]:
    """
    Extract candidate arithmetic expressions from arbitrary text.

    Heuristic:
    - Find spans of digits/operators/parentheses.
    - Filter out strings without at least one operator.
    - Return up to `max_expressions` unique expressions (longest first).
    """
    candidates = _EXPR_PATTERN.findall(text)
    cleaned: List[str] = []

    for c in candidates:
        c_stripped = c.strip()
        if not c_stripped:
            continue
        if not any(op in c_stripped for op in "+-*/"):
            continue
        cleaned.append(c_stripped)

    # dedupe
    unique: List[str] = []
    seen = set()
    for c in cleaned:
        if c not in seen:
            seen.add(c)
            unique.append(c)

    # longest first
    unique.sort(key=len, reverse=True)
    return unique[:max_expressions]


def extract_numbers_from_text(text: str) -> List[float]:
    """
    Extract numeric values (ints/floats) from text.
    """
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    out: List[float] = []
    for n in nums:
        try:
            out.append(float(n))
        except ValueError:
            continue
    return out


def approximately_equal(a: float, b: float, cfg: MathInvariantConfig) -> bool:
    """
    Check approximate equality with absolute and relative tolerance.
    """
    if abs(a - b) <= cfg.tol_abs:
        return True
    denom = max(abs(a), abs(b), 1.0)
    if abs(a - b) / denom <= cfg.tol_rel:
        return True
    return False


# ---------------------------------------------------------------------------
# Public API: try_eval_simple_math & math_invariant_check
# ---------------------------------------------------------------------------

def try_eval_simple_math(expr: str) -> Optional[float]:
    """
    Backwards-compatible entry point:
    - Delegates to safe_eval_math_expression.
    """
    return safe_eval_math_expression(expr)


def math_invariant_check(
    user_query: str,
    llm_answer: str,
    config: MathInvariantConfig = DEFAULT_MATH_CONFIG,
) -> str:
    """
    Enforce or annotate arithmetic invariants based on the user query
    and the model's answer.

    Behavior:
    - Extract up to config.max_expressions arithmetic expressions from `user_query`.
    - Evaluate each expression safely.
    - Extract all numeric values from `llm_answer`.
    - Align expressions with numbers (in order) and compare.
    - If mismatches are found:
        - If config.enforce_correction: return a corrected answer.
        - Else: annotate the answer with a note about inconsistencies.

    If no clear expressions or numbers are found, returns llm_answer unchanged.
    """

    exprs = extract_math_expressions(user_query, max_expressions=config.max_expressions)
    if not exprs:
        # maybe the entire query is just an expression like "1+1"
        val_direct = safe_eval_math_expression(user_query)
        if val_direct is None:
            return llm_answer
        exprs = [user_query.strip()]

    evaluated = []
    for expr in exprs:
        val = safe_eval_math_expression(expr)
        if val is not None and not math.isnan(val) and not math.isinf(val):
            evaluated.append((expr, val))

    if not evaluated:
        return llm_answer

    ans_nums = extract_numbers_from_text(llm_answer)
    if not ans_nums:
        # answer has no numeric content to check
        return llm_answer

    mismatches = []
    corrected_fragments = []
    first_corrected = False

    for (expr, true_val), ans_val in zip(evaluated, ans_nums):
        if approximately_equal(true_val, ans_val, config):
            continue
        msg = (
            f"For the expression `{expr}`, standard arithmetic gives {true_val}, "
            f"but the answer contains {ans_val}."
        )
        mismatches.append(msg)
        if config.enforce_correction and not first_corrected:
            first_corrected = True
            corrected_fragments.append(
                f"According to standard arithmetic, the correct result for `{expr}` is {true_val}."
            )

    if not mismatches:
        return llm_answer

    mismatch_text = "\n".join(mismatches)

    if config.enforce_correction:
        correction_text = "\n".join(corrected_fragments)
        return (
            f"{correction_text}\n\n"
            f"The model previously answered:\n{llm_answer}\n\n"
            f"Details about inconsistencies:\n{mismatch_text}\n"
        )
    else:
        return (
            f"{llm_answer}\n\n"
            f"Note: There appear to be arithmetic inconsistencies.\n"
            f"{mismatch_text}\n"
        )
