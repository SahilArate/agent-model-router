"""Everything the API needs to build and run a workflow, assembled in one place."""

import logging
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

from app.agents.common import VerifierFactory
from app.core.config import API_KEY_ENV, Settings, get_settings
from app.history.store import DEFAULT_HISTORY_PATH, HistoryEntry, HistoryStore
from app.llm.backends import MockBackend
from app.llm.client import LLMClient, build_default_client
from app.llm.simulated import SimulatedLLM
from app.registry.capability import CapabilityRegistry
from app.registry.catalog import ModelCatalog
from app.registry.models import ModelProfile, Provider
from app.router.engine import ModelRouter
from app.router.policy import RoutingPolicy
from app.verification.judge import estimated_judge_cost
from app.workflow.executor import RoutedExecutor
from app.workflow.runner import MultiAgentWorkflow
from app.workflow.trace import CallTrace

logger = logging.getLogger(__name__)

# backend/app/api/services.py -> repository root is three levels above "app"
_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DEFAULT_PROFILES_PATH = _DATA_DIR / "capability_profiles.json"
DEFAULT_LIVE_PROFILES_PATH = _DATA_DIR / "live_capability_profiles.json"
DEFAULT_BENCHMARK_PATH = _DATA_DIR / "benchmark_results.json"


class Mode(StrEnum):
    MOCK = "mock"  # simulated models, free and offline
    LIVE = "live"  # real providers through LiteLLM


class NoModelsError(Exception):
    """No enabled models are available for the requested mode."""


class MissingKeysError(NoModelsError):
    """Live models are enabled but their provider API keys are not set."""


class InvalidJudgeError(Exception):
    """The requested or configured judge model cannot be used."""


@dataclass(frozen=True)
class RunPlan:
    workflow: MultiAgentWorkflow
    judge_model_id: str | None  # None means the judge is picked automatically for each call


@dataclass(frozen=True)
class CallPlan:
    executor: RoutedExecutor
    verifiers: VerifierFactory
    judge_model_id: str | None


@dataclass
class Services:
    catalog: ModelCatalog
    registry: CapabilityRegistry
    settings: Settings
    mock_client: LLMClient
    live_client: LLMClient
    # Measured profiles of real models. Kept apart from the simulated ones: they describe
    # different models, and mixing them would let simulated skill numbers route real calls.
    live_registry: CapabilityRegistry = field(default_factory=CapabilityRegistry)
    policy: RoutingPolicy = field(default_factory=RoutingPolicy)
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH
    history: HistoryStore = field(default_factory=HistoryStore)

    def models_for(self, mode: Mode) -> list[ModelProfile]:
        is_mock = mode is Mode.MOCK
        return [m for m in self.catalog.all() if (m.provider is Provider.MOCK) == is_mock]

    def require_keys(self, models: list[ModelProfile]) -> None:
        """Fail before any call when an enabled live model has no API key."""
        configured = set(self.settings.configured_providers)
        missing = {
            m.provider.value: API_KEY_ENV[m.provider.value]
            for m in models
            if m.provider.value not in configured
        }
        if missing:
            affected = sorted(m.id for m in models if m.provider.value in missing)
            raise MissingKeysError(
                f"live mode needs {', '.join(sorted(missing.values()))} for "
                f"{', '.join(affected)}; set it on the server or disable those models"
            )

    def judge_for(self, mode: Mode, requested: str | None = None) -> ModelProfile | None:
        """The dedicated judge for a run, or None to let the verifier pick one per call.

        A judge named in the request must be usable. The JUDGE_MODEL setting is applied when it
        belongs to this mode's models, and ignored in the other mode so one setting can serve
        both the simulated and the live demo.
        """
        pool = self.models_for(mode)
        wanted = requested or self.settings.judge_model
        if not wanted:
            return None

        match = next((m for m in pool if m.id == wanted), None)
        if match is not None:
            return match

        if requested is None:
            if wanted not in {m.id for m in self.catalog.all(enabled_only=False)}:
                raise InvalidJudgeError(f"JUDGE_MODEL '{wanted}' is not in the model catalog")
            if mode is Mode.MOCK:
                return None
        available = ", ".join(m.id for m in pool) or "none"
        raise InvalidJudgeError(
            f"judge '{wanted}' is not an enabled {mode.value} model (available: {available})"
        )

    def policy_for(self, models: list[ModelProfile], judge: ModelProfile | None) -> RoutingPolicy:
        """Routing policy whose verification cost is what one judge call really costs."""
        priced = judge or min(models, key=lambda m: estimated_judge_cost(m))
        return replace(self.policy, verify_cost_usd=estimated_judge_cost(priced))

    def strongest(self, mode: Mode) -> ModelProfile | None:
        """The model an 'always use the best' setup would pick. The savings baseline."""
        enabled = [m for m in self.models_for(mode) if m.enabled]
        return max(enabled, key=lambda m: (m.tier.rank, m.input_price_per_mtok), default=None)

    def record_call(
        self,
        trace: CallTrace,
        source: str,
        mode: Mode,
        *,
        baseline_cost_usd: float | None = None,
    ) -> None:
        """Log one routed call. A logging failure must never break the request."""
        if not trace.attempts or trace.decision is None:
            return
        final = trace.attempts[-1]
        best = self.strongest(mode)
        try:
            self.history.record(
                HistoryEntry(
                    source=source,
                    mode=mode.value,
                    model_id=final.model_id,
                    routing_mode=trace.decision.mode.value,
                    accepted=trace.accepted,
                    cost_usd=trace.cost_usd,
                    baseline_cost_usd=(
                        baseline_cost_usd
                        if baseline_cost_usd is not None
                        else (best.cost(final.input_tokens, final.output_tokens) if best else 0.0)
                    ),
                    input_tokens=final.input_tokens,
                    output_tokens=final.output_tokens,
                    escalations=trace.escalations,
                    judge_used=any(
                        c.judge_model is not None for a in trace.attempts for c in a.checks
                    ),
                )
            )
        except Exception:  # noqa: BLE001 - history is best effort
            logger.exception("could not record call history")

    def _assemble(self, mode: Mode, judge_model: str | None) -> CallPlan:
        """The router, executor and verifiers for a mode. Shared by every entry point."""
        models = self.models_for(mode)
        if not models:
            raise NoModelsError(
                f"no enabled {mode.value} models in the catalog"
                + (
                    " (verify pricing in models.json, set enabled to true and add API keys)"
                    if mode is Mode.LIVE
                    else ""
                )
            )
        if mode is Mode.LIVE:
            self.require_keys(models)
        judge = self.judge_for(mode, judge_model)

        # A dedicated judge never writes answers, so it can never grade its own work.
        workers = [m for m in models if judge is None or m.id != judge.id]
        if not workers:
            raise NoModelsError(
                f"no model is left for routing after reserving '{judge.id}' as the judge"
                if judge
                else "no models available"
            )

        client = self.mock_client if mode is Mode.MOCK else self.live_client
        registry = self.registry if mode is Mode.MOCK else self.live_registry
        router = ModelRouter(workers, registry, self.policy_for(models, judge))
        verifiers = VerifierFactory(
            client=client,
            judge_candidates=tuple(models),
            judge_model_id=judge.id if judge else None,
        )
        return CallPlan(
            executor=RoutedExecutor(router, client),
            verifiers=verifiers,
            judge_model_id=judge.id if judge else None,
        )

    def plan_run(self, mode: Mode, *, max_steps: int, judge_model: str | None = None) -> RunPlan:
        plan = self._assemble(mode, judge_model)
        workflow = MultiAgentWorkflow(plan.executor, plan.verifiers, max_steps=max_steps)
        return RunPlan(workflow=workflow, judge_model_id=plan.judge_model_id)

    def plan_incumbent(self, mode: Mode) -> RoutedExecutor | None:
        """An executor that always uses the strongest model: what an app does without a router."""
        best = self.strongest(mode)
        if best is None:
            return None
        if mode is Mode.LIVE:
            self.require_keys([best])
        client = self.mock_client if mode is Mode.MOCK else self.live_client
        registry = self.registry if mode is Mode.MOCK else self.live_registry
        router = ModelRouter([best], registry, self.policy_for([best], None))
        return RoutedExecutor(router, client)

    def plan_call(self, mode: Mode, *, judge_model: str | None = None) -> CallPlan:
        """What a single routed call needs, without the multi-agent workflow around it."""
        return self._assemble(mode, judge_model)


def build_services(settings: Settings | None = None) -> Services:
    settings = settings or get_settings()

    registry = CapabilityRegistry()
    if DEFAULT_PROFILES_PATH.exists():
        registry.load(DEFAULT_PROFILES_PATH)

    live_registry = CapabilityRegistry()
    if DEFAULT_LIVE_PROFILES_PATH.exists():
        live_registry.load(DEFAULT_LIVE_PROFILES_PATH)

    return Services(
        catalog=ModelCatalog.from_file(),
        registry=registry,
        live_registry=live_registry,
        settings=settings,
        mock_client=LLMClient(MockBackend(responder=SimulatedLLM())),
        live_client=build_default_client(settings),
        history=HistoryStore.open_or_memory(DEFAULT_HISTORY_PATH),
    )