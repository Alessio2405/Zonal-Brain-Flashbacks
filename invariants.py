"""
invariants.py

Pluggable local consistency priors ("invariants") used to evaluate
LLM answers relative to a user query.

Key ideas:
- Invariants are small, modular components (classes) implementing:
    run(user_query, answer) -> (score, [violations])
- run_invariants(...) just loops over a list of invariants and
  combines their scores by weights. No hardcoded branching.
- Default invariants:
    - MathInvariant      : checks simple arithmetic consistency
    - CoverageInvariant  : checks that key query terms appear in answer
    - LengthInvariant    : checks that answer length is not absurdly short

Public API:
- InvariantViolation
- InvariantReport
- BaseInvariant (for extension)
- MathInvariant, CoverageInvariant, LengthInvariant
- run_invariants(user_query, answer, invariants=None, ok_threshold=0.6)
- try_eval_simple_math(expr)
- math_invariant_check(user_query, answer)  (compat helper)
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import List, Tuple, Optional, Sequence


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class InvariantViolation:
    name: str        # e.g. "math", "coverage", "length"
    message: str
    severity: float  # 0..1 (1 = very severe)


@dataclass
class InvariantReport:
    ok: bool         # score >= ok_threshold
    score: float     # 0..1 (1 = fully consistent)
    violations: List[InvariantViolation]


# ---------------------------------------------------------------------------
# Base class for invariants
# ---------------------------------------------------------------------------

class BaseInvariant:
    """
    Base class for an invariant.

    Subclasses must implement:
        run(self, user_query, answer) -> (score, [InvariantViolation])

    Conventions:
    - score is in [0, 1], where 1 = perfect, 0 = totally violated.
    - violations is empty when there is nothing to complain about.
    """

    def __init__(self, name: str, weight: float = 1.0, enabled: bool = True):
        self.name = name
        self.weight = float(weight)
        self.enabled = bool(enabled)

    def run(self, user_query: str, answer: str) -> Tuple[float, List[InvariantViolation]]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Math support (used by MathInvariant + helpers)
# ---------------------------------------------------------------------------

def _approximately_equal(a: float, b: float, tol_abs: float, tol_rel: float) -> bool:
    if abs(a - b) <= tol_abs:
        return True
    denom = max(abs(a), abs(b), 1.0)
    if abs(a - b) / denom <= tol_rel:
        return True
    return False


def _safe_eval_math_expression(expr: str) -> Optional[float]:
    """
    Safely evaluate a math expression using a restricted AST-based evaluator.
    Supported:
        - numbers (int/float)
        - unary +/- 
        - binary ops +, -, *, /, //, %, **
        - parentheses
    """

    class SafeMathEval(ast.NodeVisitor):
        def visit(self, node):  # type: ignore[override]
            if isinstance(node, ast.Expression):
                return self.visit(node.body)
            if isinstance(node, ast.Constant):  # py3.8+
                if isinstance(node.value, (int, float)):
                    return float(node.value)
                raise ValueError(f"Unsupported constant type: {type(node.value)}")
            if isinstance(node, ast.Num):  # older versions
                return float(node.n)
            if isinstance(node, ast.UnaryOp):
                return self._eval_unary(node)
            if isinstance(node, ast.BinOp):
                return self._eval_binop(node)
            raise ValueError(f"Unsupported node type: {type(node).__name__}")

        def _eval_unary(self, node: ast.UnaryOp) -> float:
            if isinstance(node.op, ast.UAdd):
                return +self.visit(node.operand)
            if isinstance(node.op, ast.USub):
                return -self.visit(node.operand)
            raise ValueError(f"Unsupported unary op: {type(node.op)}")

        def _eval_binop(self, node: ast.BinOp) -> float:
            left = self.visit(node.left)
            right = self.visit(node.right)
            op = node.op
            if isinstance(op, ast.Add):
                return left + right
            if isinstance(op, ast.Sub):
                return left - right
            if isinstance(op, ast.Mult):
                return left * right
            if isinstance(op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError("division by zero")
                return left / right
            if isinstance(op, ast.FloorDiv):
                if right == 0:
                    raise ZeroDivisionError("division by zero")
                return left // right
            if isinstance(op, ast.Mod):
                if right == 0:
                    raise ZeroDivisionError("mod by zero")
                return left % right
            if isinstance(op, ast.Pow):
                return left ** right
            raise ValueError(f"Unsupported binary op: {type(op)}")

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


_MATH_EXPR_PATTERN = re.compile(r"[0-9\.\s\+\-\*\/\(\)]+")


def _extract_math_expressions(text: str, max_expressions: int = 3) -> List[str]:
    candidates = _MATH_EXPR_PATTERN.findall(text)
    cleaned: List[str] = []

    for c in candidates:
        c_stripped = c.strip()
        if not c_stripped:
            continue
        if not any(op in c_stripped for op in "+-*/"):
            continue
        cleaned.append(c_stripped)

    unique: List[str] = []
    seen = set()
    for c in cleaned:
        if c not in seen:
            seen.add(c)
            unique.append(c)

    unique.sort(key=len, reverse=True)
    return unique[:max_expressions]


def _extract_numbers_from_text(text: str) -> List[float]:
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    out: List[float] = []
    for n in nums:
        try:
            out.append(float(n))
        except ValueError:
            continue
    return out


# ---------------------------------------------------------------------------
# Concrete invariants
# ---------------------------------------------------------------------------

class MathInvariant(BaseInvariant):
    """
    Checks whether simple arithmetic expressions in the query are respected
    by numerical content in the answer.

    This is deliberately narrow, but parametric:
    - max_expressions
    - tol_abs / tol_rel
    """

    def __init__(
        self,
        max_expressions: int = 3,
        tol_abs: float = 1e-9,
        tol_rel: float = 1e-6,
        weight: float = 0.4,
        enabled: bool = True,
    ):
        super().__init__(name="math", weight=weight, enabled=enabled)
        self.max_expressions = max_expressions
        self.tol_abs = tol_abs
        self.tol_rel = tol_rel

    def run(self, user_query: str, answer: str) -> Tuple[float, List[InvariantViolation]]:
        exprs = _extract_math_expressions(user_query, max_expressions=self.max_expressions)
        if not exprs:
            # no obvious arithmetic in query
            return 1.0, []

        targets: List[float] = []
        for e in exprs:
            v = _safe_eval_math_expression(e)
            if v is not None and not math.isnan(v) and not math.isinf(v):
                targets.append(v)

        if not targets:
            # couldn't evaluate anything, don't penalize
            return 1.0, []

        nums = _extract_numbers_from_text(answer)
        violations: List[InvariantViolation] = []

        if not nums:
            violations.append(
                InvariantViolation(
                    name=self.name,
                    message="Query contains arithmetic expressions, but the answer contains no numeric values.",
                    severity=0.7,
                )
            )
            return 0.0, violations

        mismatches = 0
        total_pairs = min(len(targets), len(nums))
        for t_val, a_val in zip(targets, nums):
            if not _approximately_equal(t_val, a_val, self.tol_abs, self.tol_rel):
                mismatches += 1
                violations.append(
                    InvariantViolation(
                        name=self.name,
                        message=f"Expected ≈ {t_val} from query, but answer contains {a_val}.",
                        severity=0.6,
                    )
                )

        if total_pairs == 0:
            return 1.0, violations

        mismatch_ratio = mismatches / total_pairs
        score = max(0.0, 1.0 - mismatch_ratio)
        return score, violations


# Tiny stopword set – but you can override via constructor
_DEFAULT_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else",
    "when", "what", "why", "how", "is", "are", "was", "were",
    "of", "in", "on", "for", "to", "from", "with", "about",
    "as", "at", "by", "it", "this", "that", "these", "those",
    "i", "you", "he", "she", "they", "we", "do", "does", "did",
    "be", "have", "has", "had", "can", "could", "would",
    "should", "may", "might", "will", "shall",
}


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


class CoverageInvariant(BaseInvariant):
    """
    Heuristic: important content words from query should appear in answer.

    - min_token_len: ignore very short tokens
    - stopwords: ignore generic words
    - low_coverage_threshold: below this, we create a violation
    """

    def __init__(
        self,
        min_token_len: int = 4,
        stopwords: Optional[set[str]] = None,
        low_coverage_threshold: float = 0.4,
        weight: float = 0.35,
        enabled: bool = True,
    ):
        super().__init__(name="coverage", weight=weight, enabled=enabled)
        self.min_token_len = min_token_len
        self.stopwords = stopwords if stopwords is not None else _DEFAULT_STOPWORDS
        self.low_coverage_threshold = low_coverage_threshold

    def run(self, user_query: str, answer: str) -> Tuple[float, List[InvariantViolation]]:
        q_tokens = _tokenize(user_query)
        a_text = answer.lower()

        content_tokens = [
            t for t in q_tokens
            if len(t) >= self.min_token_len and t not in self.stopwords
        ]
        if not content_tokens:
            return 1.0, []

        uniq_content = list(set(content_tokens))
        matched = 0
        for t in uniq_content:
            if t in a_text:
                matched += 1

        coverage_ratio = matched / len(uniq_content)
        score = coverage_ratio
        violations: List[InvariantViolation] = []

        if coverage_ratio < self.low_coverage_threshold:
            violations.append(
                InvariantViolation(
                    name=self.name,
                    message=(
                        f"Low coverage of key query terms "
                        f"({matched}/{len(uniq_content)} content tokens mentioned)."
                    ),
                    severity=0.5,
                )
            )

        return score, violations


class LengthInvariant(BaseInvariant):
    """
    Simple length sanity check.

    - query_len_threshold: only enforce if query is at least this many tokens.
    - min_ratio: answer tokens >= min_ratio * query_tokens.
    - min_abs: answer tokens >= min_abs (floor).
    """

    def __init__(
        self,
        query_len_threshold: int = 8,
        min_ratio: float = 0.4,
        min_abs: int = 5,
        weight: float = 0.25,
        enabled: bool = True,
    ):
        super().__init__(name="length", weight=weight, enabled=enabled)
        self.query_len_threshold = query_len_threshold
        self.min_ratio = min_ratio
        self.min_abs = min_abs

    def run(self, user_query: str, answer: str) -> Tuple[float, List[InvariantViolation]]:
        q_tokens = _tokenize(user_query)
        a_tokens = _tokenize(answer)

        q_len = len(q_tokens)
        a_len = len(a_tokens)

        if q_len < self.query_len_threshold:
            return 1.0, []

        expected_min = max(self.min_abs, int(self.min_ratio * q_len))
        if a_len >= expected_min:
            return 1.0, []

        score = max(0.0, a_len / max(expected_min, 1))
        violations = [
            InvariantViolation(
                name=self.name,
                message=(
                    f"Answer is very short relative to query "
                    f"({a_len} tokens vs expected >= {expected_min})."
                ),
                severity=0.4,
            )
        ]
        return score, violations


# ---------------------------------------------------------------------------
# Default invariant set & runner
# ---------------------------------------------------------------------------

DEFAULT_INVARIANTS: List[BaseInvariant] = [
    MathInvariant(),
    CoverageInvariant(),
    LengthInvariant(),
]


def run_invariants(
    user_query: str,
    answer: str,
    invariants: Optional[Sequence[BaseInvariant]] = None,
    ok_threshold: float = 0.6,
) -> InvariantReport:
    """
    Run a list of invariants and combine their scores.

    Args:
        user_query: original question
        answer: LLM answer to evaluate
        invariants: Optional sequence of BaseInvariant instances. If None,
                    uses DEFAULT_INVARIANTS.
        ok_threshold: final score threshold for considering the answer "ok".

    Returns:
        InvariantReport(ok, score, violations)
    """
    invs = list(invariants) if invariants is not None else DEFAULT_INVARIANTS

    total_weight = 0.0
    weighted_score = 0.0
    all_violations: List[InvariantViolation] = []

    for inv in invs:
        if not inv.enabled or inv.weight <= 0.0:
            continue
        score, violations = inv.run(user_query, answer)
        weighted_score += inv.weight * max(0.0, min(1.0, score))
        total_weight += inv.weight
        all_violations.extend(violations)

    if total_weight == 0.0:
        # no invariants enabled – treat as ok
        return InvariantReport(ok=True, score=1.0, violations=[])

    final_score = max(0.0, min(1.0, weighted_score / total_weight))
    ok = final_score >= ok_threshold
    return InvariantReport(ok=ok, score=final_score, violations=all_violations)


# ---------------------------------------------------------------------------
# Compatibility helpers (if you want the old simple API)
# ---------------------------------------------------------------------------

def try_eval_simple_math(expr: str) -> Optional[float]:
    return _safe_eval_math_expression(expr)


def math_invariant_check(user_query: str, llm_answer: str) -> str:
    """
    Simple wrapper around MathInvariant. If there's a math mismatch,
    prepend a correction note; otherwise, return the answer unchanged.
    """
    inv = MathInvariant(weight=1.0, enabled=True)
    score, violations = inv.run(user_query, llm_answer)
    if not violations:
        return llm_answer

    lines = []
    for v in violations:
        lines.append(f"- {v.message}")
    violation_text = "\n".join(lines)

    return (
        f"According to basic arithmetic, there are inconsistencies.\n"
        f"Details:\n{violation_text}\n\n"
        f"Original answer:\n{llm_answer}"
    )
