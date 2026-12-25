"""Typed contracts and settings."""

from decimal import ROUND_CEILING, Decimal
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Braces are excluded because the id is used as a Redis Cluster hash tag.
TaskId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._:-]{1,128}$")]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BreakerState(StrEnum):
    CLOSED = "closed"
    DEGRADED = "degraded"
    OPEN = "open"
    HALF_OPEN = "half_open"


class Route(StrEnum):
    PRIMARY = "primary"
    LOCAL = "local"
    DENY = "deny"


class Reason(StrEnum):
    OK = "ok"
    RETRY = "retry_downgraded"
    PROBE = "half_open_probe"
    LOOP = "loop_detected"
    PROBE_IN_FLIGHT = "probe_in_flight"
    BUDGET = "budget_exceeded"


class Match(StrEnum):
    """How a step matched an earlier one."""

    NONE = "none"
    EXACT = "exact"
    SEMANTIC = "semantic"


class Usage(Frozen):
    """Integer nano-USD, so repeated additions never drift."""

    cost_nano_usd: int = Field(ge=0)
    tokens: int = Field(ge=0)


class Price(Frozen):
    input_usd_per_mtok: Decimal = Field(ge=0)
    output_usd_per_mtok: Decimal = Field(ge=0)

    def usage(self, input_tokens: int, output_tokens: int) -> Usage:
        # USD per million tokens equals 1000 nano-USD per token.
        nano = (self.input_usd_per_mtok * input_tokens + self.output_usd_per_mtok * output_tokens) * 1000
        return Usage(
            cost_nano_usd=int(nano.to_integral_value(rounding=ROUND_CEILING)),
            tokens=input_tokens + output_tokens,
        )


class Step(Frozen):
    """The step an agent just finished, judged before its next LLM call is paid for.

    An empty step (no tool, args or observation) is checked against the budget only.
    """

    task_id: TaskId
    tool: str = ""
    args: JsonValue = None
    observation: str = ""
    # Identifies the LLM request, so a transport resend is not mistaken for an agent repeat.
    request_hash: str = ""

    @property
    def is_empty(self) -> bool:
        return not (self.tool or self.args or self.observation)


class Decision(Frozen):
    task_id: str
    reservation_id: str
    route: Route
    state: BreakerState
    reason: Reason
    match: Match
    streak: int


class TaskSnapshot(Frozen):
    task_id: str
    state: BreakerState
    streak: int
    trips: int
    spent: Usage
    reserved: Usage


class Policy(Frozen):
    max_cost_usd: Decimal = Field(default=Decimal("1.00"), gt=0)
    max_tokens: int = Field(default=200_000, gt=0)
    window: int = Field(default=12, ge=1)
    action_similarity: float = Field(default=0.90, ge=0, le=1)
    observation_similarity: float = Field(default=0.90, ge=0, le=1)
    downgrade_streak: int = Field(default=2, ge=1)
    kill_streak: int = Field(default=3, ge=1)
    # Tools that legitimately return the same answer many times. Downgraded, never loop-killed.
    poll_tools: frozenset[str] = frozenset()
    cooldown_s: int = Field(default=60, ge=1)
    state_ttl_s: int = Field(default=86_400, ge=1)
    reservation_ttl_s: int = Field(default=300, ge=1)

    @property
    def max_cost_nano_usd(self) -> int:
        return int(self.max_cost_usd * 1_000_000_000)


class Settings(BaseSettings):
    """Read from FINOPS_* environment variables, e.g. FINOPS_POLICY__MAX_TOKENS."""

    model_config = SettingsConfigDict(env_prefix="FINOPS_", env_nested_delimiter="__", frozen=True)

    redis_url: str = "redis://127.0.0.1:6390/0"
    primary_url: str = "http://127.0.0.1:8101"
    local_url: str = "http://127.0.0.1:11434"
    local_model: str = "qwen2.5:1.5b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    request_timeout_s: float = Field(default=120.0, gt=0)
    default_max_output_tokens: int = Field(default=1024, gt=0)
    prices: dict[str, Price] = Field(default_factory=dict)
    policy: Policy = Policy()

    @model_validator(mode="after")
    def _reservation_outlives_calls(self) -> Self:
        # A local attempt can be followed by a primary fallback, so two timeouts must fit.
        if self.policy.reservation_ttl_s <= 2 * self.request_timeout_s:
            raise ValueError("policy.reservation_ttl_s must exceed twice request_timeout_s")
        return self
