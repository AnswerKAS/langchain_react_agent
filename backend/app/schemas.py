from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="ID сессии/диалога (thread_id для LangGraph)")
    message: str = Field(..., description="Сообщение пользователя")


class Classification(BaseModel):
    category: str
    service: Optional[str] = None
    subservice: Optional[str] = None
    summary: str = Field(..., description="Короткое резюме обращения")


class ChatResponse(BaseModel):
    reply: str = Field(..., description="Текстовый ответ агента (в т.ч. уточняющий вопрос)")
    need_clarification: bool = Field(
        ..., description="True, если агенту нужно ещё уточнение от пользователя"
    )
    classification: Optional[Classification] = Field(
        None, description="Итоговая категоризация, если агент уже определился"
    )
