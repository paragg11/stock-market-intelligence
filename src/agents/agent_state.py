
import json

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4


def utc_now():
    return datetime.now(timezone.utc).isoformat()


# ==========================================
# AGENT EXECUTION STATUS
# ==========================================

class AgentStatus(str, Enum):

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


# ==========================================
# STANDARD AGENT RESULT
# ==========================================

@dataclass
class AgentResult:

    agent_name: str

    status: AgentStatus

    data: dict[str, Any] = field(
        default_factory=dict
    )

    error: str | None = None

    execution_time: float = 0.0

    timestamp: str = field(
        default_factory=utc_now
    )

    def to_dict(self):

        result = asdict(self)

        result["status"] = self.status.value

        return result


# ==========================================
# SHARED AGENT STATE
# ==========================================

@dataclass
class AgentState:

    query: str

    ticker: str

    request_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    created_at: str = field(
        default_factory=utc_now
    )

    context: dict[str, Any] = field(
        default_factory=dict
    )

    results: dict[str, AgentResult] = field(
        default_factory=dict
    )

    statuses: dict[str, AgentStatus] = field(
        default_factory=dict
    )

    execution_history: list[dict] = field(
        default_factory=list
    )

    errors: list[dict] = field(
        default_factory=list
    )

    final_decision: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self):

        self.query = self.query.strip()

        self.ticker = self.ticker.strip().upper()

        if not self.query:

            raise ValueError(
                "Query cannot be empty."
            )

        if not self.ticker:

            raise ValueError(
                "Ticker cannot be empty."
            )

    # --------------------------------------
    # UPDATE SHARED CONTEXT
    # --------------------------------------

    def update_context(self, key, value):

        self.context[key] = value

    def get_context(self, key, default=None):

        return self.context.get(
            key, default
        )

    # --------------------------------------
    # UPDATE AGENT STATUS
    # --------------------------------------

    def set_status(self, agent_name, status):

        self.statuses[agent_name] = status

    def get_status(self, agent_name):

        return self.statuses.get(
            agent_name,
            AgentStatus.PENDING,
        )

    # --------------------------------------
    # STORE AGENT RESULTS
    # --------------------------------------

    def add_result(self, result):

        self.results[result.agent_name] = result

        self.set_status(
            result.agent_name,
            result.status,
        )

        self.execution_history.append(
            result.to_dict()
        )

        if result.status == AgentStatus.FAILED:

            self.errors.append({

                "agent": result.agent_name,

                "error": result.error,

                "timestamp": result.timestamp,
            })

    def get_result(self, agent_name):

        return self.results.get(agent_name)

    def get_agent_data(self, agent_name):

        result = self.get_result(agent_name)

        if (
            result is None
            or result.status != AgentStatus.SUCCESS
        ):

            return {}

        return result.data

    # --------------------------------------
    # CHECK EXECUTION STATUS
    # --------------------------------------

    def has_errors(self):

        return bool(self.errors)

    def successful_agents(self):

        return [

            name

            for name, status in self.statuses.items()

            if status == AgentStatus.SUCCESS
        ]

    def failed_agents(self):

        return [

            name

            for name, status in self.statuses.items()

            if status == AgentStatus.FAILED
        ]

    # --------------------------------------
    # SERIALIZE SHARED STATE
    # --------------------------------------

    def to_dict(self):

        return {

            "request_id": self.request_id,

            "query": self.query,

            "ticker": self.ticker,

            "created_at": self.created_at,

            "context": self.context,

            "results": {

                name: result.to_dict()

                for name, result in self.results.items()
            },

            "statuses": {

                name: status.value

                for name, status in self.statuses.items()
            },

            "execution_history":
                self.execution_history,

            "errors": self.errors,

            "final_decision":
                self.final_decision,
        }

    def to_json(self):

        return json.dumps(

            self.to_dict(),

            indent=4,

            allow_nan=False,
        )
