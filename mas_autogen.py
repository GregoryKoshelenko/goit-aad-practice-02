"""Той самий кейс в AutoGen AgentChat: Swarm, де агенти самі передають розмову один одному.

Модель сценарна (mock), MCP-сервер, guardrails та сценарії ті самі, що й у LangGraph.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMessageTermination
from autogen_agentchat.messages import HandoffMessage, ToolCallRequestEvent
from autogen_agentchat.teams import Swarm
from autogen_core import FunctionCall
from autogen_core.models import CreateResult, FunctionExecutionResultMessage, RequestUsage, UserMessage
from autogen_core.tools import BaseTool
from autogen_ext.models.replay import ReplayChatCompletionClient
from autogen_ext.tools.mcp import StdioServerParams, create_mcp_server_session, mcp_server_tools
from pydantic import BaseModel

from guardrails import ARG_SCHEMAS, RISKY_TOOLS, TOOL_PERMISSIONS, check_input, check_tool_call, check_tool_result, redact
from scenarios import FAQ_Q, ORDER_Q, REFUND_Q, ROUTES, TECH_Q, next_step

PROMPTS = {
    "triage": "Визнач тему запиту й передай його orders, billing або tech. На загальні питання відповідай сам за довідкою.",
    "orders": "Статус і доставка замовлень. Повернення передай billing.",
    "billing": "Платежі та повернення. Перед поверненням перевір замовлення.",
    "tech": "Проблеми із сайтом. Питання про гроші передай billing.",
}
HANDOFFS = {"triage": ["orders", "billing", "tech"], "orders": ["billing"], "billing": ["orders"], "tech": ["billing"]}


class ScriptedClient(ReplayChatCompletionClient):
    """Mock-модель: повертає рішення зі scenarios.py."""

    def __init__(self, agent: str):
        super().__init__([], model_info={"vision": False, "function_calling": True, "json_output": False,
                                         "family": "unknown", "structured_output": False})
        self.agent, self.query, self.done = agent, "", 0

    async def create(self, messages, **kwargs) -> CreateResult:
        query = [m.content for m in messages if isinstance(m, UserMessage) and m.source == "user"][-1]
        if query != self.query:
            self.query, self.done = query, 0
        data = [json.loads(r.content) for m in messages if isinstance(m, FunctionExecutionResultMessage)
                for r in m.content if not r.name.startswith("transfer_to_")]
        if self.agent == "triage" and ROUTES[query] != "triage":
            step = (f"transfer_to_{ROUTES[query]}", {})
        else:
            step = next_step(self.agent, query, self.done, data)
        self.done += 1
        content = step if isinstance(step, str) else [
            FunctionCall(id=f"call_{self.agent}_{self.done}", name=step[0], arguments=json.dumps(step[1]))]
        return CreateResult(finish_reason="stop" if isinstance(step, str) else "function_calls", content=content,
                            usage=RequestUsage(prompt_tokens=0, completion_tokens=0), cached=False)


class GuardedTool(BaseTool[BaseModel, str]):
    """MCP-інструмент із тими самими перевірками, що й вузли tools та approval у LangGraph."""

    def __init__(self, agent: str, mcp_tool, approve):
        super().__init__(ARG_SCHEMAS[mcp_tool.name], str, mcp_tool.name, mcp_tool.description)
        self.agent, self.mcp_tool, self.approve = agent, mcp_tool, approve

    async def run(self, args: BaseModel, cancellation_token) -> str:
        values = args.model_dump()
        if reason := check_tool_call(self.agent, self.name, values):
            return json.dumps({"error": f"заблоковано guardrail: {reason}"}, ensure_ascii=False)
        if self.name in RISKY_TOOLS and not self.approve(self.name, values):
            return json.dumps({"error": "оператор відхилив"}, ensure_ascii=False)
        result = await self.mcp_tool.run_json(values, cancellation_token)
        return check_tool_result("".join(block.text for block in result))


async def build_team(session, params, approve) -> Swarm:
    tools = await mcp_server_tools(params, session=session)
    agents = [AssistantAgent(
        name, model_client=ScriptedClient(name), system_message=PROMPTS[name], handoffs=HANDOFFS[name],
        tools=[GuardedTool(name, t, approve) for t in tools if t.name in TOOL_PERMISSIONS[name]],
    ) for name in PROMPTS]
    # Текстове повідомлення агента є відповіддю клієнту; ліміт повідомлень захищає від нескінченних передач
    stop = MaxMessageTermination(30)
    for name in PROMPTS:
        stop = stop | TextMessageTermination(name)
    return Swarm(agents, termination_condition=stop)


async def ask(team: Swarm, query: str, trace: list | None = None) -> dict:
    if reason := check_input(query):
        return {"answer": f"Запит заблоковано: {reason}.", "handoffs": [], "tools": []}
    result = await team.run(task=query)
    if trace is not None:
        trace.append({"query": query, "events": trace_of(result.messages)})
    return {
        "answer": redact(result.messages[-1].to_text())[0],
        "handoffs": [f"{m.source} -> {m.target}" for m in result.messages if isinstance(m, HandoffMessage)],
        "tools": [c.name for m in result.messages if isinstance(m, ToolCallRequestEvent) for c in m.content
                  if not c.name.startswith("transfer_to_")],
    }


def trace_of(messages: list) -> list[dict]:
    """Trace з подій AutoGen: хто, що і на якій мілісекунді. Персональні дані замасковано."""
    start = messages[0].created_at
    return [{"offset_ms": round((m.created_at - start).total_seconds() * 1000, 1), "agent": m.source,
             "event": type(m).__name__, "output": redact(m.to_text())[0][:300]} for m in messages]


async def main() -> None:
    params = StdioServerParams(command=sys.executable, args=[str(Path(__file__).with_name("mcp_server.py"))])
    print("AutoGen Swarm, модель сценарна (mock), без LLM")
    trace = []
    for decision in (False, True):
        def approve(tool, args):
            print(f"  [оператор] {tool} {json.dumps(args, ensure_ascii=False)}: {'approve' if decision else 'reject'}")
            return decision

        async with create_mcp_server_session(params) as session:
            await session.initialize()
            team = await build_team(session, params, approve)
            for query in (ORDER_Q, REFUND_Q):
                print(f"- {query}\n  {json.dumps(await ask(team, query, trace), ensure_ascii=False)}")
            if decision:
                for query in (TECH_Q, FAQ_Q):
                    team = await build_team(session, params, approve)  # новий клієнт, нова розмова
                    print(f"- {query}\n  {json.dumps(await ask(team, query, trace), ensure_ascii=False)}")
    Path("trace_autogen.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTrace: trace_autogen.json. Запит: {trace[-2]['query']}")
    for e in trace[-2]["events"]:
        print(f"  +{e['offset_ms']} мс {e['agent']} [{e['event']}]")


if __name__ == "__main__":
    asyncio.run(main())
