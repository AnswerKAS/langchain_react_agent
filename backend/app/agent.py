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

Вся справочная информация (категории/сервисы/подсервисы) приходит агенту
ТОЛЬКО через MCP-инструменты get_categories/get_services/get_subservices
(mcp_server/catalog.py) — никаких локальных файлов с промптами/каталогом
backend сам не читает.

"Skill" в терминологии этого файла — это дополнительный локальный
инструмент submit_classification: агент обязан его вызвать, когда готов
выдать финальный результат категоризации. Так мы получаем СТРУКТУРИРОВАННЫЙ
результат (JSON), а не пытаемся распарсить свободный текст модели.
"""

# os нужен только для чтения переменных окружения (адреса Ollama/MCP-сервера).
import os
# Optional используется в типах полей, которые не обязаны быть заполнены
# (например, service/subservice — они применимы не для всех категорий).
from typing import Optional

# AIMessage — сообщение от модели (может содержать текст и/или tool_calls).
# ToolMessage — результат выполнения инструмента, который LangGraph кладёт
# обратно в историю после каждого вызова tool'а.
from langchain_core.messages import AIMessage, ToolMessage
# Декоратор @tool превращает обычную Python-функцию в LangChain-инструмент:
# автоматически строит JSON-схему аргументов (из args_schema/сигнатуры) и
# описание (из docstring), которые модель видит и использует для вызова.
from langchain_core.tools import tool
# Обёртка над Ollama, реализующая интерфейс LangChain chat-модели —
# благодаря этому её можно передать в create_react_agent как есть.
from langchain_ollama import ChatOllama
# MemorySaver — checkpointer LangGraph, хранящий состояние графа (историю
# сообщений) в памяти процесса, с ключом по thread_id (у нас — session_id).
from langgraph.checkpoint.memory import MemorySaver
# Готовый конструктор ReAct-агента: собирает граф "LLM -> (tool_calls?) ->
# выполнить инструменты -> вернуться к LLM -> ... -> финальный ответ".
from langgraph.prebuilt import create_react_agent
# Клиент, который умеет подключаться к одному или нескольким MCP-серверам
# и превращать их инструменты в обычные LangChain-инструменты.
from langchain_mcp_adapters.client import MultiServerMCPClient
# BaseModel/Field — pydantic-схема аргументов локального инструмента
# submit_classification. LangChain конвертирует её в JSON Schema, которую
# видит модель при выборе, как вызвать инструмент.
from pydantic import BaseModel, Field

# Адрес Ollama. По умолчанию — localhost (для запуска backend вне Docker);
# в docker-compose.yml переопределяется на http://host.docker.internal:11434,
# т.к. Ollama работает на хосте, а не в контейнере.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# Имя модели Ollama, которую агент должен использовать для рассуждений.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
# Адрес MCP-сервера с каталогом категорий/сервисов (streamable-http эндпоинт).
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://mcp-server:8001/mcp")

# Разрешённые категории обращения. Дублируются текстом в SYSTEM_PROMPT
# (агент должен использовать эти названия дословно), а также фактически
# существуют как ключи каталога на стороне mcp_server/catalog.py —
# при изменении списка нужно синхронизировать оба места.
CATEGORIES = [
    "Инцидентный запрос",
    "Сервисный запрос",
    "Запрос на доступы",
    "Разблокировка",
    "Вопрос не относится к ИТ",
]

# Системный промпт агента. Подставляем список категорий, чтобы не
# дублировать его отдельно в двух местах текста промпта.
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


# Схема аргументов финального инструмента классификации. Совпадает по
# полям с моделью Classification из schemas.py (используется для ответа API).
class ClassificationArgs(BaseModel):
    category: str = Field(description="Одна из разрешённых категорий, дословно")
    service: Optional[str] = Field(default=None, description="Сервис из каталога, если применим")
    subservice: Optional[str] = Field(
        default=None, description="Подсервис из каталога, если применим"
    )
    summary: str = Field(description="Краткое резюме сути обращения одним предложением")


# Локальный "финализирующий" инструмент. У него нет побочных эффектов
# (ничего не пишет в БД и т.п.) — сам факт вызова с конкретными
# аргументами и есть результат: main.py потом достаёт эти аргументы из
# истории сообщений функцией extract_classification() и возвращает их
# клиенту как структурированный JSON. Так надёжнее, чем просить модель
# написать JSON текстом и парсить его руками.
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
    # Текст ответа не используется приложением напрямую (важны только
    # аргументы вызова), но должен быть непустым: он попадает в историю
    # как ToolMessage и виден модели на следующем шаге как подтверждение
    # успешного вызова.
    return "Категоризация зафиксирована."


# Модуль-level кэш собранного графа агента. LangGraph-граф и MCP-клиент
# недёшево собирать (клиент открывает сетевое соединение до MCP-сервера),
# поэтому создаём их один раз на процесс, а не на каждый HTTP-запрос.
_agent_cache = None


async def get_agent():
    """Ленивая инициализация агента + MCP-клиента (создаются один раз)."""
    # global нужен, чтобы присвоить значение переменной модуля, а не
    # создать одноимённую локальную переменную функции.
    global _agent_cache
    if _agent_cache is not None:
        return _agent_cache

    # MultiServerMCPClient умеет держать несколько именованных подключений
    # ("catalog" — произвольное имя, используется только для логов/ошибок);
    # streamable_http — транспорт, которым mcp_server/server.py публикует
    # свои инструменты (см. mcp.run(transport="streamable-http")).
    mcp_client = MultiServerMCPClient(
        {
            "catalog": {
                "url": MCP_SERVER_URL,
                "transport": "streamable_http",
            }
        }
    )
    # get_tools() асинхронно подключается к MCP-серверу(ам), получает
    # список опубликованных инструментов (get_categories, get_services,
    # get_subservices) и оборачивает каждый в LangChain BaseTool —
    # для агента они неотличимы от локального @tool ниже.
    mcp_tools = await mcp_client.get_tools()
    # Итоговый набор инструментов агента: удалённые (MCP) + один локальный.
    tools = mcp_tools + [submit_classification]

    # ChatOllama — тонкая обёртка над HTTP API Ollama. temperature=0 — для
    # задачи классификации нужна максимальная детерминированность, а не
    # креативность в ответах.
    llm = ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=OLLAMA_MODEL,
        temperature=0,
    )

    # Хранилище истории диалога графа. Ключ — thread_id, который мы
    # прокидываем как session_id из запроса (см. main.py и config ниже).
    checkpointer = MemorySaver()

    # Собираем сам ReAct-граф: на каждом шаге llm либо отвечает текстом,
    # либо просит вызвать один/несколько tools; LangGraph сам выполняет
    # вызванные инструменты и возвращает управление модели с их
    # результатами (ToolMessage), пока модель не остановится на обычном
    # текстовом ответе.
    agent = create_react_agent(
        llm,
        tools,
        # state_modifier — параметр именно этой версии langgraph.prebuilt
        # (в более новых версиях библиотеки аналогичный параметр называется
        # prompt); передаёт системный промпт, который подставляется перед
        # историей сообщений на каждом обращении к модели.
        state_modifier=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )
    _agent_cache = agent
    return agent


def extract_classification(messages) -> Optional[dict]:
    """Достаём аргументы вызова submit_classification из истории сообщений,
    если агент в этом ходе его вызвал."""
    # Идём с конца истории: если submit_classification вызывался несколько
    # раз (не должно происходить в норме), нас интересует последний вызов.
    for msg in reversed(messages):
        # tool_calls есть только у AIMessage, и то не у каждого — только у
        # тех, где модель решила вызвать инструмент(ы), а не ответить текстом.
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                if call["name"] == "submit_classification":
                    # call["args"] — уже провалидированный pydantic'ом
                    # (по ClassificationArgs) словарь с category/service/
                    # subservice/summary, готовый к передаче в Classification(...).
                    return call["args"]
    return None


def last_ai_text(messages) -> str:
    # Идём с конца, чтобы найти последний по времени текстовый ответ
    # модели пользователю (а не промежуточные шаги рассуждения).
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
    # В этой функции идём В ПРЯМОМ порядке (в отличие от extract_classification):
    # здесь достаточно первого найденного подтверждения, а не последнего.
    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.name == "submit_classification":
            return str(msg.content)
    return None
