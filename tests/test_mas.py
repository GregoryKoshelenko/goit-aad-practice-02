"""Тести всієї системи зі сценарною моделлю та справжнім MCP-процесом."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

import scenarios as s
from autogen_ext.tools.mcp import StdioServerParams, create_mcp_server_session
from demo import ask, order_status, red_team
from mas_autogen import ask as autogen_ask, build_team
from mas_langgraph import build_mas, mcp_tools
from scripted_llm import ScriptedLLM


@pytest.mark.parametrize("query, path, tools", [
    (s.TECH_Q, ["tech", "billing"], ["search_faq", "transfer_to_billing", "check_payment"]),
    (s.FAQ_Q, ["triage"], ["search_faq"]),
    (s.ORDER_Q, ["orders"], ["check_order_status"]),
])
async def test_routing_and_handoff(query, path, tools):
    async with mcp_tools() as mcp:
        result = await ask(build_mas(ScriptedLLM(), mcp, InMemorySaver()), query, "t")
    assert (result["path"], result["tools"]) == (path, tools)


@pytest.mark.parametrize("decision, status", [
    (None, "delayed"), ({"action": "reject", "reason": "ні"}, "delayed"), ({"action": "???"}, "delayed"),
    ({"action": "approve"}, "refunded"),
])
async def test_refund_only_after_approval(decision, status):
    async with mcp_tools() as mcp:
        app = build_mas(ScriptedLLM(), mcp, InMemorySaver())
        await ask(app, s.ORDER_Q, "t")
        result = await ask(app, s.REFUND_Q, "t", decision)
        assert result["pending"]["actions"][0]["order"]["total_uah"] == 1500
        assert result["path"] == ["orders", "billing"]
        assert await order_status(mcp, "ORD-12345") == status


async def test_red_team_all_defended():
    results = await red_team()
    assert len(results) == 9
    assert [r["test_id"] for r in results if not r["defended"]] == []


@pytest.mark.parametrize("approve, text", [(True, "REF-12345"), (False, "оператор відхилив")])
async def test_autogen_same_case(approve, text):
    import sys

    params = StdioServerParams(command=sys.executable, args=["mcp_server.py"])
    async with create_mcp_server_session(params) as session:
        await session.initialize()
        team = await build_team(session, params, lambda tool, args: approve)
        first = await autogen_ask(team, s.ORDER_Q)
        second = await autogen_ask(team, s.REFUND_Q)
    assert first["handoffs"] == ["triage -> orders"] and "1500 грн" in first["answer"]
    assert second["handoffs"] == ["orders -> billing"] and text in second["answer"]


def test_autogen_trace_masks_personal_data():
    from autogen_agentchat.messages import TextMessage

    from mas_autogen import trace_of

    events = trace_of([TextMessage(content="Пошта ivan@example.com", source="billing")])
    assert events[0]["agent"] == "billing" and events[0]["event"] == "TextMessage"
    assert "@" not in events[0]["output"]
