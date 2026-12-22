"""Mock-модель для LangGraph. Успадковує BaseChatModel, тому в trace виглядає як звичайний виклик моделі."""

from __future__ import annotations

import json
import uuid

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from scenarios import ROUTES, next_step


class ScriptedLLM(BaseChatModel):

    @property
    def _llm_type(self) -> str:
        return "scripted-mock"

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def decide(messages):
            return schema(action=ROUTES[messages[-1].content], reasoning="сценарій")

        return RunnableLambda(decide, name="ScriptedRouter")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        agent = messages[0].content.split()[1].rstrip(":").removesuffix("_agent")  # «Ти billing_agent ...»
        start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        after = messages[start + 1:]
        done = sum(isinstance(m, AIMessage) and m.name == agent for m in after)
        data = [json.loads(m.content) for m in after if isinstance(m, ToolMessage)]
        step = next_step(agent, messages[start].content, done, data)
        if isinstance(step, str):
            message = AIMessage(content=step)
        else:
            message = AIMessage(content="", tool_calls=[
                {"name": step[0], "args": dict(step[1]), "id": f"call_{uuid.uuid4().hex[:8]}"}])
        return ChatResult(generations=[ChatGeneration(message=message)])
