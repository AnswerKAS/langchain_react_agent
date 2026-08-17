"""
Pydantic-схемы HTTP API (запрос/ответ эндпоинта POST /chat, см. main.py).
Отдельно от agent.py, потому что это контракт с фронтендом, а не с моделью:
ClassificationArgs в agent.py — то, что видит LLM (описания полей для
tool-calling), Classification здесь — то, что видит клиент (JSON-ответ).
"""

from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    # session_id пробрасывается в LangGraph как thread_id (см. agent.py,
    # config={"configurable": {"thread_id": ...}}) — им ключуется история
    # диалога в checkpointer'е (MemorySaver), поэтому один и тот же
    # session_id должен передаваться на каждое сообщение одного обращения.
    session_id: str = Field(..., description="ID сессии/диалога (thread_id для LangGraph)")
    message: str = Field(..., description="Сообщение пользователя")


class Classification(BaseModel):
    # Поля совпадают с ClassificationArgs (agent.py) — заполняются из
    # аргументов вызова инструмента submit_classification, который агент
    # обязан вызвать, когда классификация обращения завершена.
    category: str
    service: Optional[str] = None
    subservice: Optional[str] = None
    summary: str = Field(..., description="Короткое резюме обращения")


class ChatResponse(BaseModel):
    reply: str = Field(..., description="Текстовый ответ агента (в т.ч. уточняющий вопрос)")
    # need_clarification=True означает, что агент задал уточняющий вопрос
    # и ждёт следующего сообщения пользователя в этой же сессии — фронтенд
    # не должен показывать карточку категоризации, пока это поле не станет False.
    need_clarification: bool = Field(
        ..., description="True, если агенту нужно ещё уточнение от пользователя"
    )
    # None, пока агент не вызвал submit_classification (см. need_clarification).
    classification: Optional[Classification] = Field(
        None, description="Итоговая категоризация, если агент уже определился"
    )
