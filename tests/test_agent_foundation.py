
import json
import unittest

from src.agents import (
    AgentState,
    AgentResult,
    AgentStatus,
    BaseAgent,
)


# ==========================================
# MOCK AGENTS
# ==========================================

class SuccessfulAgent(BaseAgent):

    def execute(self, state):

        return {

            "ticker": state.ticker,

            "records": 100,
        }


class FailingAgent(BaseAgent):

    def execute(self, state):

        raise ValueError(
            "Simulated agent failure"
        )


class InvalidAgent(BaseAgent):

    def execute(self, state):

        return "Invalid output"


class NonSerializableAgent(BaseAgent):

    def execute(self, state):

        return {"invalid": {1, 2, 3}}


class DependentAgent(BaseAgent):

    def execute(self, state):

        data = self.require_agent(

            state,

            "data_agent",
        )

        return {

            "processed_records":
                data["records"],
        }


# ==========================================
# UNIT TESTS
# ==========================================

class TestAgentFoundation(unittest.TestCase):

    def setUp(self):

        self.state = AgentState(

            query="Analyse Reliance",

            ticker="reliance.ns",
        )

    def test_state_initialization(self):

        self.assertEqual(

            self.state.ticker,

            "RELIANCE.NS",
        )

        self.assertTrue(
            self.state.request_id
        )

    def test_empty_query(self):

        with self.assertRaises(ValueError):

            AgentState(

                query="",

                ticker="RELIANCE.NS",
            )

    def test_empty_ticker(self):

        with self.assertRaises(ValueError):

            AgentState(

                query="Analyse stock",

                ticker="",
            )

    def test_context_management(self):

        self.state.update_context(

            "period",

            "5y",
        )

        self.assertEqual(

            self.state.get_context("period"),

            "5y",
        )

    def test_default_agent_status(self):

        self.assertEqual(

            self.state.get_status("data_agent"),

            AgentStatus.PENDING,
        )

    def test_successful_agent(self):

        agent = SuccessfulAgent("data_agent")

        result = agent.run(self.state)

        self.assertEqual(

            result.status,

            AgentStatus.SUCCESS,
        )

        self.assertEqual(

            result.data["records"],

            100,
        )

    def test_failed_agent(self):

        agent = FailingAgent("risk_agent")

        result = agent.run(self.state)

        self.assertEqual(

            result.status,

            AgentStatus.FAILED,
        )

        self.assertTrue(
            self.state.has_errors()
        )

    def test_invalid_agent_output(self):

        agent = InvalidAgent("invalid_agent")

        result = agent.run(self.state)

        self.assertEqual(

            result.status,

            AgentStatus.FAILED,
        )

    def test_non_serializable_output(self):

        agent = NonSerializableAgent(
            "invalid_json_agent"
        )

        result = agent.run(self.state)

        self.assertEqual(

            result.status,

            AgentStatus.FAILED,
        )

    def test_execution_history(self):

        agent = SuccessfulAgent("data_agent")

        agent.run(self.state)

        self.assertEqual(

            len(self.state.execution_history),

            1,
        )

    def test_execution_time(self):

        agent = SuccessfulAgent("data_agent")

        result = agent.run(self.state)

        self.assertGreaterEqual(

            result.execution_time,

            0,
        )

    def test_agent_dependency(self):

        data_agent = SuccessfulAgent(
            "data_agent"
        )

        technical_agent = DependentAgent(
            "technical_agent"
        )

        data_agent.run(self.state)

        result = technical_agent.run(
            self.state
        )

        self.assertEqual(

            result.data["processed_records"],

            100,
        )

    def test_missing_dependency(self):

        agent = DependentAgent(
            "technical_agent"
        )

        result = agent.run(self.state)

        self.assertEqual(

            result.status,

            AgentStatus.FAILED,
        )

    def test_successful_agents(self):

        agent = SuccessfulAgent("data_agent")

        agent.run(self.state)

        self.assertIn(

            "data_agent",

            self.state.successful_agents(),
        )

    def test_failed_agents(self):

        agent = FailingAgent("risk_agent")

        agent.run(self.state)

        self.assertIn(

            "risk_agent",

            self.state.failed_agents(),
        )

    def test_json_serialization(self):

        agent = SuccessfulAgent("data_agent")

        agent.run(self.state)

        output = json.loads(
            self.state.to_json()
        )

        self.assertEqual(

            output["ticker"],

            "RELIANCE.NS",
        )

        self.assertEqual(

            output["statuses"]["data_agent"],

            "success",
        )


if __name__ == "__main__":

    unittest.main()
