
import json
import logging
import time

from abc import ABC, abstractmethod

from .agent_state import (
    AgentState,
    AgentResult,
    AgentStatus,
)


logger = logging.getLogger(__name__)


# ==========================================
# ABSTRACT BASE AGENT
# ==========================================

class BaseAgent(ABC):

    def __init__(self, name, description=""):

        if not name.strip():

            raise ValueError(
                "Agent name cannot be empty."
            )

        self.name = name

        self.description = description

    # --------------------------------------
    # AGENT-SPECIFIC IMPLEMENTATION
    # --------------------------------------

    @abstractmethod
    def execute(self, state: AgentState) -> dict:

        """
        Implement the agent-specific task.

        Every agent must return a dictionary
        containing JSON-compatible values.
        """

        raise NotImplementedError

    # --------------------------------------
    # STANDARD AGENT EXECUTION WORKFLOW
    # --------------------------------------

    def run(self, state: AgentState) -> AgentResult:

        start_time = time.perf_counter()

        logger.info(
            "Starting agent: %s | Ticker: %s",
            self.name,
            state.ticker,
        )

        state.set_status(

            self.name,

            AgentStatus.RUNNING,
        )

        try:

            data = self.execute(state)

            if not isinstance(data, dict):

                raise TypeError(
                    "Agent output must be a dictionary."
                )

            # Validate machine-readable output.

            json.dumps(
                data,
                allow_nan=False,
            )

            result = AgentResult(

                agent_name=self.name,

                status=AgentStatus.SUCCESS,

                data=data,

                execution_time=round(

                    time.perf_counter()
                    - start_time,

                    6,
                ),
            )

            logger.info(

                "Agent completed: %s",

                self.name,
            )

        except Exception as exc:

            result = AgentResult(

                agent_name=self.name,

                status=AgentStatus.FAILED,

                error=(
                    f"{type(exc).__name__}: {exc}"
                ),

                execution_time=round(

                    time.perf_counter()
                    - start_time,

                    6,
                ),
            )

            logger.exception(

                "Agent failed: %s",

                self.name,
            )

        state.add_result(result)

        return result

    # --------------------------------------
    # DEPENDENCY VALIDATION
    # --------------------------------------

    def require_agent(self, state, agent_name):

        result = state.get_result(agent_name)

        if (
            result is None
            or result.status != AgentStatus.SUCCESS
        ):

            raise RuntimeError(

                f"Required agent '{agent_name}' "
                "has not completed successfully."
            )

        return result.data

    # --------------------------------------
    # AGENT INFORMATION
    # --------------------------------------

    def get_info(self):

        return {

            "name": self.name,

            "description": self.description,

            "class": self.__class__.__name__,
        }
