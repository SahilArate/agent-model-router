"""Free, deterministic checks that run before any paid judge.

Each check is exact and costs nothing. A failure never needs a judge. A conclusive pass (only
the arithmetic check can give one) proves the answer, so the judge is skipped as well. Checks
that cannot apply to an answer pass quietly and leave the decision to the next check.
"""

import ast
import json
import operator
import re

from app.verification.checks import extract_json_text, non_empty
from app.verification.types import Check, CheckResult, CheckStatus, VerificationContext

_CODE_BLOCK = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_NUMBER = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")
_CUE = re.compile(
    r"\b(compute|calculate|calculation|evaluate|solve|what is|what's|how much|sum|product)\b|=",
    re.IGNORECASE,
)
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
MAX_PROMPT_WORDS = 20
MAX_EXPONENT = 64
MAX_ABS = 1e18


class PythonSyntaxCheck:
    """Any fenced Python code in the answer must at least parse. Nothing is ever executed."""

    name = "python_syntax"

    async def run(self, ctx: VerificationContext) -> CheckResult:
        for block in _CODE_BLOCK.findall(ctx.output):
            try:
                ast.parse(block)
            except SyntaxError as error:
                return CheckResult(self.name, CheckStatus.FAIL, f"line {error.lineno}: {error.msg}")
        return CheckResult(self.name, CheckStatus.PASS)


class JsonCheck:
    """The answer must be valid JSON (used when the client asked for JSON output)."""

    name = "json"

    async def run(self, ctx: VerificationContext) -> CheckResult:
        try:
            json.loads(extract_json_text(ctx.output))
        except (ValueError, TypeError) as error:
            return CheckResult(self.name, CheckStatus.FAIL, f"not valid JSON: {error}")
        return CheckResult(self.name, CheckStatus.PASS, "valid")


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _evaluate(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError("exponent too large")
        result = _OPERATORS[type(node.op)](left, right)
        if abs(result) > MAX_ABS:
            raise ValueError("result too large")
        return result
    raise ValueError("unsupported expression")


def find_arithmetic(prompt: str) -> float | None:
    """The value of the one arithmetic expression the prompt asks for, or None.

    Deliberately strict: a short prompt with an arithmetic cue ("what is", "=", "calculate")
    and exactly one evaluable expression. Anything else is left to the judge.
    """
    if len(prompt.split()) > MAX_PROMPT_WORDS or not _CUE.search(prompt):
        return None
    text = prompt.replace("×", "*").replace("÷", "/").replace("^", "**")
    text = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    values = []
    for candidate in re.findall(r"[\d(][\d\s+\-*/().]*[\d)]", text):
        if not re.search(r"[\d)]\s*[-+*/]", candidate):
            continue
        try:
            values.append(_evaluate(ast.parse(candidate.strip(), mode="eval")))
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
            continue
    return values[0] if len(values) == 1 else None


def _numbers_in(text: str) -> list[float]:
    return [float(token.replace(",", "")) for token in _NUMBER.findall(text)]


class ArithmeticCheck:
    """The final number in the answer must equal the computed value. A match is conclusive."""

    name = "arithmetic"

    def __init__(self, expected: float) -> None:
        self._expected = expected

    def _matches(self, value: float) -> bool:
        if float(self._expected).is_integer():
            return value == self._expected
        return abs(value - self._expected) <= max(0.005, 1e-6 * abs(self._expected))

    async def run(self, ctx: VerificationContext) -> CheckResult:
        numbers = _numbers_in(ctx.output)
        if not numbers:
            return CheckResult(self.name, CheckStatus.PASS, "no number to check")
        candidates = [numbers[-1]]
        if "=" in ctx.output:  # "17 x 23 = 391 (check: 400 - 9)": accept the number after "="
            after = _numbers_in(ctx.output.rsplit("=", 1)[1])
            candidates += after[:1]
        if any(self._matches(c) for c in candidates):
            detail = f"= {self._expected:g}"
            return CheckResult(self.name, CheckStatus.PASS, detail, conclusive=True)
        return CheckResult(
            self.name, CheckStatus.FAIL, f"the correct value is {self._expected:g}"
        )


def checks_for_prompt(prompt: str, *, wants_json: bool = False) -> list[Check]:
    """Every free check that applies, cheapest first."""
    checks: list[Check] = [non_empty()]
    if wants_json:
        checks.append(JsonCheck())
    checks.append(PythonSyntaxCheck())
    expected = find_arithmetic(prompt)
    if expected is not None:
        checks.append(ArithmeticCheck(expected))
    return checks