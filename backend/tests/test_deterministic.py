import pytest
from fastapi.testclient import TestClient
from routing_helpers import ScriptedLLM, make_model
from test_gateway_api import make_services

from app.api.factory import create_app
from app.verification.deterministic import (
    ArithmeticCheck,
    JsonCheck,
    PythonSyntaxCheck,
    checks_for_prompt,
    find_arithmetic,
)
from app.verification.pipeline import VerificationPipeline
from app.verification.types import CheckResult, CheckStatus, VerificationContext


def ctx(output: str, prompt: str = "") -> VerificationContext:
    return VerificationContext(
        task_prompt=prompt, output=output, worker_model=make_model("w", "small", 1, 1)
    )


# ---- python syntax -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("output", "status"),
    [
        ("```python\nx = 1\nprint(x)\n```", CheckStatus.PASS),
        ("```python\ndef f(:\n  pass\n```", CheckStatus.FAIL),
        ("No code here.", CheckStatus.PASS),
        ("```js\nthis is not python (\n```", CheckStatus.PASS),
        ("```py\nok = 1\n```\n```python\nbad = (\n```", CheckStatus.FAIL),
    ],
)
async def test_python_syntax(output, status):
    assert (await PythonSyntaxCheck().run(ctx(output))).status is status


async def test_python_is_parsed_never_run():
    result = await PythonSyntaxCheck().run(ctx("```python\nraise SystemExit(1)\n```"))
    assert result.status is CheckStatus.PASS


# ---- json ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("output", "status"),
    [
        ('{"a": 1}', CheckStatus.PASS),
        ('```json\n{"a": 1}\n```', CheckStatus.PASS),
        ("{a: 1", CheckStatus.FAIL),
        ("Sure! here you go", CheckStatus.FAIL),
    ],
)
async def test_json(output, status):
    assert (await JsonCheck().run(ctx(output))).status is status


# ---- finding the arithmetic in a prompt --------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "value"),
    [
        ("What is 17 * 23?", 391),
        ("Calculate (12 + 8) / 4", 5),
        ("12345 + 6789 =", 19134),
        ("what's 2^10", 1024),
        ("What is 1,200 x 3?", 3600),
        ("Compute 7 ÷ 2", 3.5),
    ],
)
def test_finds_the_expression_in_short_arithmetic_prompts(prompt, value):
    assert find_arithmetic(prompt) == value


@pytest.mark.parametrize(
    "prompt",
    [
        "Call me on 555-1234",  # no arithmetic cue
        "What is the date 2024-01-05?",  # leading zeros are not numbers
        "What is 1 / 0?",  # cannot be evaluated
        "What is 9 ** 9 ** 9?",  # absurd size
        "What is 3 + 4 and also 5 * 6?",  # two expressions: ambiguous
        "Please summarise this long paragraph about revenue, where profit = 5 - 3 percent "
        "of the total and the board asked about several other things as well today",
        "Explain recursion.",
    ],
)
def test_ambiguous_or_unsafe_prompts_are_left_to_the_judge(prompt):
    assert find_arithmetic(prompt) is None


# ---- checking the answer -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expected", "output", "status", "conclusive"),
    [
        (391, "17 × 23 = 391.", CheckStatus.PASS, True),
        (391, "The answer is 1,0391", CheckStatus.FAIL, False),
        (1234, "It equals 1,234", CheckStatus.PASS, True),
        (391, "17 x 23 = 391 (check: 400 - 9)", CheckStatus.PASS, True),
        (391, "17 x 23 = 392.", CheckStatus.FAIL, False),
        (5 / 3, "About 1.67", CheckStatus.PASS, True),
        (5 / 3, "About 1.7", CheckStatus.FAIL, False),
        (391, "three hundred and ninety-one", CheckStatus.PASS, False),  # cannot judge words
    ],
)
async def test_arithmetic_check(expected, output, status, conclusive):
    result = await ArithmeticCheck(expected).run(ctx(output))
    assert (result.status, result.conclusive) == (status, conclusive)


def test_checks_for_prompt_adds_only_what_applies():
    names = lambda checks: [c.name for c in checks]  # noqa: E731
    assert names(checks_for_prompt("Tell me a story")) == ["non_empty", "python_syntax"]
    assert names(checks_for_prompt("What is 2 + 2?", wants_json=True)) == [
        "non_empty",
        "json",
        "python_syntax",
        "arithmetic",
    ]


# ---- the pipeline --------------------------------------------------------------------------------


class Stub:
    def __init__(self, name, status=CheckStatus.PASS, conclusive=False):
        self.name, self._status, self._conclusive = name, status, conclusive
        self.ran = 0

    async def run(self, _ctx):
        self.ran += 1
        return CheckResult(self.name, self._status, conclusive=self._conclusive)


async def test_a_conclusive_pass_skips_the_remaining_checks():
    proof, judge = Stub("proof", conclusive=True), Stub("judge")
    report = await VerificationPipeline([proof, judge]).verify(ctx("x"))
    assert report.passed and report.conclusive
    assert judge.ran == 0


async def test_an_ordinary_pass_still_runs_every_check():
    first, judge = Stub("first"), Stub("judge")
    report = await VerificationPipeline([first, judge]).verify(ctx("x"))
    assert report.passed and not report.conclusive
    assert judge.ran == 1


# ---- end to end through the gateway: the point of the feature ------------------------------------

HIGH = {"x-router-risk": "high"}  # high risk normally pays for a judge on every call


def post(llm, prompt, headers=HIGH):
    client = TestClient(create_app(make_services(llm)))
    body = {"messages": [{"role": "user", "content": prompt}]}
    return client.post("/v1/chat/completions", json=body, headers=headers).json()


def test_a_proven_arithmetic_answer_costs_no_judge_call():
    llm = ScriptedLLM({("unknown", "mock-frontier"): "17 × 23 = 391"})
    body = post(llm, "What is 17 * 23?")

    assert llm.calls_for("judge") == []
    assert body["router"]["judge_used"] is False
    assert "arithmetic" in body["router"]["verified_by"]


def test_other_high_risk_answers_still_get_a_judge():
    llm = ScriptedLLM({("unknown", "mock-frontier"): "Contracts carry several risks."})
    body = post(llm, "Summarise the contract risks.")

    assert len(llm.calls_for("judge")) == 1
    assert body["router"]["judge_used"] is True


def test_a_wrong_arithmetic_answer_is_rejected_without_paying_a_judge():
    llm = ScriptedLLM(
        {("unknown", m): "17 × 23 = 392" for m in ("mock-small", "mock-mid", "mock-frontier")}
    )
    client = TestClient(create_app(make_services(llm)))
    body = {"messages": [{"role": "user", "content": "What is 17 * 23?"}]}

    response = client.post("/v1/chat/completions", json=body, headers=HIGH)

    assert response.status_code == 422
    assert llm.calls_for("judge") == []


def test_invalid_json_is_refused_when_json_was_requested():
    llm = ScriptedLLM(
        {("unknown", m): "Sure thing!" for m in ("mock-small", "mock-mid", "mock-frontier")}
    )
    client = TestClient(create_app(make_services(llm)))
    body = {
        "messages": [{"role": "user", "content": "list 3 fruits"}],
        "response_format": {"type": "json_object"},
    }

    assert client.post("/v1/chat/completions", json=body).status_code == 422