from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage

from app.agent import get_agent, extract_classification, last_ai_text
from app.schemas import ChatRequest, ChatResponse, Classification

app = FastAPI(title="IT Support Categorization Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        agent = await get_agent()
    except Exception as exc:  # сервер MCP/Ollama мог быть ещё не готов
        raise HTTPException(status_code=503, detail=f"Агент недоступен: {exc}")

    config = {"configurable": {"thread_id": req.session_id}}

    try:
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=req.message)]},
            config=config,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка агента: {exc}")

    messages = result["messages"]
    classification_args = extract_classification(messages)
    reply_text = last_ai_text(messages)

    if classification_args:
        classification = Classification(**classification_args)
        if not reply_text:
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

    return ChatResponse(
        reply=reply_text or "Уточните, пожалуйста, детали обращения.",
        need_clarification=True,
        classification=None,
    )
