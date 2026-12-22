"""Збирає ноутбук з файлів проєкту і виконує його в окремій теці. Код пишеться лише в .py, тут копій немає."""

import re
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md, new_notebook

NAME = "Task_002_Кошеленко_1.ipynb"
FILES = [("mcp_server.py", "MCP-сервер"), ("guardrails.py", "Guardrails"), ("mas_langgraph.py", "MAS у LangGraph"),
         ("scenarios.py", "Сценарії mock-моделі"), ("scripted_llm.py", "Mock-модель для LangGraph"),
         ("tracing.py", "Trace"), ("mas_autogen.py", "MAS в AutoGen"), ("demo.py", "Демонстрація і red-teaming"),
         ("tests/test_mcp_server.py", "Тести MCP"), ("tests/test_guardrails.py", "Тести guardrails"),
         ("tests/test_mas.py", "Тести системи"), ("pytest.ini", "Налаштування pytest")]

cells = [md(Path("README.md").read_text(encoding="utf-8")), md("## Залежності\nУ Colab приберіть # у наступній комірці."),
         code("# !pip install -q langgraph langchain-mcp-adapters 'mcp<2' autogen-agentchat autogen-ext pytest pytest-asyncio"),
         code("import os\nos.makedirs('tests', exist_ok=True)")]
for path, name in FILES:
    cells += [md(f"## {name}"), code(f"%%writefile {path}\n{Path(path).read_text(encoding='utf-8')}")]
cells += [md("## Запуск: LangGraph"), code("import sys\n!{sys.executable} demo.py"),
          md("## Запуск: AutoGen"), code("!{sys.executable} mas_autogen.py"),
          md("## Результати тестів"), code("!{sys.executable} -m pytest -v --no-header --color=no")]
notebook = new_notebook(cells=cells, metadata={"language_info": {"name": "python"},
                                              "kernelspec": {"name": "python3", "display_name": "Python 3"}})
with tempfile.TemporaryDirectory() as folder:  # чиста тека доводить, що ноутбук самодостатній
    NotebookClient(notebook, timeout=180, resources={"metadata": {"path": folder}}).execute()
nbformat.write(notebook, NAME)
output = "".join(o.get("text", "") for c in notebook.cells for o in c.get("outputs", []))
print(NAME, re.findall(r"=+ (.* in .*s) =+", output))
