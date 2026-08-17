from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage

from app.agent import get_agent, extract_classification, last_ai_text
from app.schemas import ChatRequest, ChatResponse, Classification

app = FastAPI(title="IT Support Categorization Agent")

# Разрешаем запросы с любого origin/метода/заголовка — это демо-проект
# с фронтендом на отдельном порту (5173), а не публичный сервис; для
# продакшена список origins стоит сузить до реального домена фронтенда.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    # Используется healthcheck'ами/оркестрацией, чтобы понять, что процесс
    # поднялся; не проверяет доступность Ollama/MCP — это делает /chat.
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        # get_agent() лениво собирает граф + подключается к MCP-серверу
        # при первом вызове (см. agent.py) — на этом шаге чаще всего
        # проявляется, что mcp-server ещё не поднялся (гонка при старте
        # docker compose) или недоступен по сети.
        agent = await get_agent()
    except Exception as exc:  # сервер MCP/Ollama мог быть ещё не готов
        raise HTTPException(status_code=503, detail=f"Агент недоступен: {exc}")

    # thread_id — ключ, по которому LangGraph checkpointer (MemorySaver в
    # agent.py) хранит историю сообщений. Один session_id = один диалог:
    # уточняющие вопросы работают, потому что каждый следующий /chat-запрос
    # с тем же session_id видит всю предыдущую историю этого обращения.
    config = {"configurable": {"thread_id": req.session_id}}

    try:
        # ainvoke прогоняет ReAct-граф до тех пор, пока модель не ответит
        # обычным текстом (не запросит очередной вызов инструмента) —
        # т.е. один HTTP-запрос может внутри содержать несколько шагов
        # "модель -> инструмент -> модель", это не видно клиенту.
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=req.message)]},
            config=config,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка агента: {exc}")

    messages = result["messages"]
    # Если среди сообщений этого хода есть вызов submit_classification —
    # обращение классифицировано; иначе агент либо задал уточняющий
    # вопрос, либо просто ответил текстом.
    classification_args = extract_classification(messages)
    reply_text = last_ai_text(messages)

    if classification_args:
        classification = Classification(**classification_args)
        if not reply_text:
            # Модель иногда вызывает submit_classification без
            # сопроводительного текста (сразу останавливается на
            # tool_call) — на этот случай собираем понятный ответ сами,
            # а не показываем пользователю пустую реплику.
            reply_text = (
                f"Готово. Категория: {classification.category}"
                + (f", сервис: {classification.service}" if classification.service else "")
                + (f", подсервис: {classification.subservice}" if classification.subservice else "")
            )
        return ChatResponse(
            reply=reply_text,
            need_clarification=False,
            classification=classification,
        )

    # submit_classification не вызывался — значит, агент либо задал
    # уточняющий вопрос (обычно reply_text уже содержит его текст), либо
    # (реже) остановился без текста — тогда подстраховываемся дефолтной
    # репликой, чтобы фронтенд не показал пустое сообщение.
    return ChatResponse(
        reply=reply_text or "Уточните, пожалуйста, детали обращения.",
        need_clarification=True,
        classification=None,
    )
