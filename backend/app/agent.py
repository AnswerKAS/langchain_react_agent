"""
Ядро агента.

Используем:
  - langchain_ollama.ChatOllama       — локальная модель qwen3.5:4b через Ollama
  - langchain_mcp_adapters             — подключение инструментов MCP-сервера
                                          (каталог категорий/сервисов)
  - langgraph.prebuilt.create_react_agent
        — готовый ReAct-граф (Reasoning+Acting: модель на каждом шаге решает,
          вызвать инструмент или ответить пользователю)
  - checkpointer (MemorySaver)         — хранит историю диалога по session_id,
                                          чтобы уточняющие вопросы работали
                                          в рамках одного обращения

"Skill" в терминологии этого проекта — это дополнительный локальный
инструмент submit_classification: агент обязан вызвать его, когда готов
выдать финальный результат категоризации. Так мы получаем СТРУКТУРИРОВАННЫЙ
результат (JSON), а не пытаемся распарсить свободный текст модели.
"""

import os
from typing import Optional

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, Field

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://mcp-server:8001/mcp")

CATEGORIES = [
    "Инцидентный запрос",
    "Сервисный запрос",
    "Запрос на доступы",
    "Разблокировка",
    "Вопрос не относится к ИТ",
]

SYSTEM_PROMPT = f"""Ты — ассистент первой линии техподдержки. Твоя задача —
классифицировать обращение пользователя, а НЕ решать его техническую проблему.

Разрешённые категории (используй только эти названия дословно):
{", ".join(CATEGORIES)}

Порядок действий:
1. Вызови get_categories, если не уверен в формулировках категорий.
2. Определи наиболее подходящую категорию.
3. Если категория НЕ "Вопрос не относится к ИТ" — вызови get_services(category),
   чтобы получить список сервисов этой категории, и выбери подходящий сервис.
4. Вызови get_subservices(category, service). Если список не пуст и по тексту
   пользователя неясно, какой именно подсервис имеется в виду — задай
   пользователю ОДИН короткий уточняющий вопрос обычным текстом (без вызова
   инструментов) и остановись, дождись ответа.
5. Если формулировка пользователя неоднозначна и подходит сразу под
   несколько категорий или сервисов — тоже задай уточняющий вопрос вместо
   того, чтобы гадать.
6. Когда ты уверен в категории (и, если применимо, в сервисе/подсервисе),
   ОБЯЗАТЕЛЬНО вызови инструмент submit_classification с финальным
   результатом. Это единственный способ завершить обращение.
7. Для категории "Вопрос не относится к ИТ" поля service и subservice
   оставь пустыми и вызови submit_classification сразу.
8. Не придумывай сервисы и подсервисы, которых нет в каталоге — бери их
   только из ответов инструментов.
9. Общайся с пользователем по-русски, кратко и вежливо.
"""


class ClassificationArgs(BaseModel):
    category: str = Field(description="Одна из разрешённых категорий, дословно")
    service: Optional[str] = Field(default=None, description="Сервис из каталога, если применим")
    subservice: Optional[str] = Field(
        default=None, description="Подсервис из каталога, если применим"
    )
    summary: str = Field(description="Краткое резюме сути обращения одним предложением")


@tool("submit_classification", args_schema=ClassificationArgs)
def submit_classification(
    category: str,
    summary: str,
    service: Optional[str] = None,
    subservice: Optional[str] = None,
) -> str:
    """Зафиксировать финальный результат категоризации обращения.

    Вызывай этот инструмент ТОЛЬКО когда полностью уверен в категории
    (и сервисе/подсервисе, если применимо). После вызова обращение
    считается классифицированным.
    """
    return "Категоризация зафиксирована."


_agent_cache = None


async def get_agent():
    """Ленивая инициализация агента + MCP-клиента (создаются один раз)."""
    global _agent_cache
    if _agent_cache is not None:
        return _agent_cache

    mcp_client = MultiServerMCPClient(
        {
            "catalog": {
                "url": MCP_SERVER_URL,
                "transport": "streamable_http",
            }
        }
    )
    mcp_tools = await mcp_client.get_tools()
    tools = mcp_tools + [submit_classification]

    llm = ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=OLLAMA_MODEL,
        temperature=0,
    )

    checkpointer = MemorySaver()

    agent = create_react_agent(
        llm,
        tools,
        state_modifier=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )
    _agent_cache = agent
    return agent


def extract_classification(messages) -> Optional[dict]:
    """Достаём аргументы вызова submit_classification из истории сообщений,
    если агент в этом ходе его вызвал."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                if call["name"] == "submit_classification":
                    return call["args"]
    return None


def last_ai_text(messages) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            if isinstance(msg.content, str):
                return msg.content
            # некоторые модели возвращают список блоков контента
            return "".join(
                block.get("text", "") for block in msg.content if isinstance(block, dict)
            )
    return ""


def tool_message_after_submit(messages) -> Optional[str]:
    """Если submit_classification был вызван, найдём его ToolMessage-подтверждение."""
    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.name == "submit_classification":
            return str(msg.content)
    return None
