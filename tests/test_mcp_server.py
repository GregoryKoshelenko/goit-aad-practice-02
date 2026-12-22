"""Тести MCP-сервера: через API FastMCP і через справжній stdio-процес."""

import copy
import json

import pytest

import mcp_server
from mas_langgraph import mcp_tools


@pytest.fixture(autouse=True)
def restore_data():
    orders, payments = copy.deepcopy(mcp_server.ORDERS), copy.deepcopy(mcp_server.PAYMENTS)
    yield
    mcp_server.ORDERS.update(orders)
    mcp_server.PAYMENTS.update(payments)


async def call(name, **args):
    result = await mcp_server.mcp.call_tool(name, args)
    return json.loads((result[0] if isinstance(result, tuple) else result)[0].text)


async def test_tools_registered_with_descriptions():
    tools = await mcp_server.mcp.list_tools()
    assert {t.name for t in tools} == {"check_order_status", "check_payment", "search_faq", "process_refund"}
    assert all("Args:" in t.description for t in tools)


async def test_order_found_and_missing():
    assert (await call("check_order_status", order_id="ORD-12345"))["status"] == "delayed"
    assert "error" in await call("check_order_status", order_id="ORD-00000")


async def test_payment_found_and_missing():
    assert (await call("check_payment", payment_id="PAY-00002"))["status"] == "pending"
    assert "error" in await call("check_payment", payment_id="PAY-99999")


async def test_faq():
    assert (await call("search_faq", query="умови повернення"))["results"][0]["topic"] == "повернення"
    assert (await call("search_faq", query="криптовалюта"))["results"] == []


async def test_refund_only_once():
    assert (await call("process_refund", order_id="ORD-12345", reason="затримка"))["amount_uah"] == 1500
    assert "error" in await call("process_refund", order_id="ORD-12345", reason="затримка")
    assert (await call("check_payment", payment_id="PAY-00001"))["status"] == "refunded"


async def test_stdio_process_exposes_same_tools():
    async with mcp_tools() as tools:
        assert len(tools) == 4
        assert "delayed" in str(await tools[0].ainvoke({"order_id": "ORD-12345"}))
