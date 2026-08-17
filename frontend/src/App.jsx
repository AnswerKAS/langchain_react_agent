import { useEffect, useRef, useState } from "react";
import axios from "axios";

function newSessionId() {
  return "sess-" + Math.random().toString(36).slice(2, 10);
}

function TicketCard({ classification }) {
  return (
    <div className="ticket">
      <div className="ticket-title">Обращение категоризировано</div>
      <div className="ticket-row">
        <span className="ticket-label">Категория</span>
        <span className="ticket-value">{classification.category}</span>
      </div>
      {classification.service && (
        <div className="ticket-row">
          <span className="ticket-label">Сервис</span>
          <span className="ticket-value">{classification.service}</span>
        </div>
      )}
      {classification.subservice && (
        <div className="ticket-row">
          <span className="ticket-label">Подсервис</span>
          <span className="ticket-value">{classification.subservice}</span>
        </div>
      )}
      <div className="ticket-row">
        <span className="ticket-label">Суть</span>
        <span className="ticket-value">{classification.summary}</span>
      </div>
    </div>
  );
}

export default function App() {
  const [sessionId, setSessionId] = useState(newSessionId());
  const [messages, setMessages] = useState([
    {
      role: "agent",
      text: "Здравствуйте! Опишите, пожалуйста, суть вашего обращения — я определю категорию и сервис.",
    },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const scrollRef = useRef(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight });
  }, [messages, loading]);

  async function send() {
    const text = input.trim();
    if (!text || loading) return;
    setInput("");
    setMessages((m) => [...m, { role: "user", text }]);
    setLoading(true);
    try {
      const { data } = await axios.post("/api/chat", {
        session_id: sessionId,
        message: text,
      });
      if (data.classification) {
        setMessages((m) => [
          ...m,
          { role: "agent", text: data.reply },
          { role: "ticket", classification: data.classification },
        ]);
      } else {
        setMessages((m) => [
          ...m,
          { role: "agent", text: data.reply, clarify: data.need_clarification },
        ]);
      }
    } catch (err) {
      setMessages((m) => [
        ...m,
        {
          role: "agent",
          text: "Ошибка обращения к агенту: " + (err?.response?.data?.detail || err.message),
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function resetSession() {
    setSessionId(newSessionId());
    setMessages([
      {
        role: "agent",
        text: "Здравствуйте! Опишите, пожалуйста, суть вашего обращения — я определю категорию и сервис.",
      },
    ]);
  }

  return (
    <div className="app">
      <div className="app-header">
        <div className="eyebrow">L1 · автокатегоризация</div>
        <h1>Агент техподдержки</h1>
        <p>ReAct-агент на LangGraph + MCP-каталог сервисов, локальная модель qwen3.5:4b</p>
      </div>

      <div className="chat-shell">
        <div className="messages" ref={scrollRef}>
          {messages.map((m, i) =>
            m.role === "ticket" ? (
              <div className="bubble-row" key={i}>
                <TicketCard classification={m.classification} />
              </div>
            ) : (
              <div className={`bubble-row ${m.role === "user" ? "user" : ""}`} key={i}>
                <div
                  className={`bubble ${m.role === "user" ? "user" : "agent"} ${
                    m.clarify ? "clarify" : ""
                  }`}
                >
                  {m.text}
                </div>
              </div>
            )
          )}
          {loading && <div className="typing">агент анализирует обращение…</div>}
        </div>
        <div className="composer">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && send()}
            placeholder="Опишите проблему или запрос…"
            disabled={loading}
          />
          <button onClick={send} disabled={loading}>
            Отправить
          </button>
        </div>
      </div>

      <div className="session-bar">
        <span>thread_id: {sessionId}</span>
        <button onClick={resetSession}>Новое обращение</button>
      </div>
    </div>
  );
}
