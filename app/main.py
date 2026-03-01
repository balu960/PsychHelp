"""FastAPI app: /chat, /chat/stream, and /health."""
from pyprojroot import here

root_dir = here()

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.config import DEFAULT_USER_ID
from app.agent.graph import create_app
from app.agent.state import AgentState
from app.agent.router import run_router
from app.agent.orchestrator import run_orchestrator
from app.agent.nodes import (
    analyze_emotion,
    retrieve_memory,
    run_compute_and_respond,
    create_calendar_from_message,
    send_slack_from_message,
    SYSTEM_PROMPT,
    GENERAL_SYSTEM_PROMPT,
    FACTUAL_SYSTEM_PROMPT,
)
from app.llm.chat import chat_stream
from app.memory.sql import (
    init_db,
    add_turn,
    add_episodic_fact,
    get_sql_memory,
    get_episodic_memory,
    create_calendar_event,
    get_calendar_events,
)
from app.memory.vector import init_vector_store, add_memory
from app.memory.retrieval import get_all_memory
from app.memory.episodic_extract import extract_episodic_facts
from app.memory.summarize import maybe_update_summary
from app.memory.embedding import embedding_service
from app.tools.python_exec import execute_python
from app.reminders import check_and_send_reminders

_stream_executor = ThreadPoolExecutor(max_workers=4)
REMINDER_CHECK_INTERVAL_SEC = 60

# Logging: timestamp, level, logger name, message
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("app.main")

# Initialize embedding model at startup when using local (sentence-transformers)
def _ensure_embedding_model():
    try:
        from app.config import OPENROUTER_API_KEY
        if not OPENROUTER_API_KEY:
            embedding_service()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting up: init DB and vector store")
    await init_db()
    try:
        await init_vector_store()
    except Exception as e:
        log.warning("Vector store init skipped or failed: %s", e)
    _ensure_embedding_model()

    # Background: check calendar reminders every REMINDER_CHECK_INTERVAL_SEC (sends Slack when event starts)
    reminder_task = None

    async def _reminder_loop():
        while True:
            try:
                await check_and_send_reminders()
                await asyncio.sleep(REMINDER_CHECK_INTERVAL_SEC)
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.warning("Reminder check failed: %s", e)
                await asyncio.sleep(REMINDER_CHECK_INTERVAL_SEC)

    reminder_task = asyncio.create_task(_reminder_loop())
    log.info("Startup complete (reminder check every %ss)", REMINDER_CHECK_INTERVAL_SEC)
    yield
    if reminder_task:
        reminder_task.cancel()
        try:
            await reminder_task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="PsychHelp", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

agent = create_app()


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str


# ---- Calendar ----
class CreateCalendarEventRequest(BaseModel):
    title: str
    start_at: str  # ISO datetime
    description: str | None = None
    end_at: str | None = None


class ExecutePythonRequest(BaseModel):
    code: str


@app.post("/tools/execute-python")
async def execute_python_endpoint(body: ExecutePythonRequest):
    """Run Python code in a sandbox (restricted builtins, timeout 5s). Returns stdout, stderr, error."""
    code = (body.code or "").strip()
    if not code:
        raise HTTPException(status_code=400, detail="code is required")
    result = execute_python(code)
    return result


def _parse_iso(s: str) -> datetime:
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail=f"Invalid datetime: {s}")


def _sse_line(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


async def _stream_chat_response(messages: list[dict]):
    """Run sync chat_stream in thread and yield SSE events."""
    queue = asyncio.Queue()

    def run():
        try:
            for chunk in chat_stream(messages):
                queue.put_nowait(chunk)
        except Exception as e:
            queue.put_nowait({"__error": str(e)})
        queue.put_nowait(None)

    loop = asyncio.get_event_loop()
    loop.run_in_executor(_stream_executor, run)

    while True:
        chunk = await queue.get()
        if chunk is None:
            break
        if isinstance(chunk, dict) and "__error" in chunk:
            yield _sse_line({"error": chunk["__error"]})
            break
        yield _sse_line({"content": chunk})


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/internal/check-reminders")
async def trigger_check_reminders():
    """Run reminder check now (events that have started → Slack). Also run automatically every 60s in background."""
    try:
        sent = await check_and_send_reminders()
        return {"ok": True, "reminders_sent": sent}
    except Exception as e:
        log.warning("check-reminders failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/calendar/events")
async def list_calendar_events(
    from_ts: str | None = Query(None, description="ISO datetime (inclusive)"),
    to_ts: str | None = Query(None, description="ISO datetime (inclusive)"),
):
    """List calendar events for the default user. Optional from_ts / to_ts for range."""
    user_id = DEFAULT_USER_ID
    from_dt = _parse_iso(from_ts) if from_ts else None
    to_dt = _parse_iso(to_ts) if to_ts else None
    if from_dt:
        from_dt = from_dt.astimezone(timezone.utc).replace(tzinfo=None)
    if to_dt:
        to_dt = to_dt.astimezone(timezone.utc).replace(tzinfo=None)
    events = await get_calendar_events(user_id, from_ts=from_dt, to_ts=to_dt)
    return {"events": events}


@app.post("/calendar/events")
async def post_calendar_event(body: CreateCalendarEventRequest):
    """Create a calendar event. Stored in DB and optionally in vector store for RAG."""
    user_id = DEFAULT_USER_ID
    start_dt = _parse_iso(body.start_at).astimezone(timezone.utc).replace(tzinfo=None)
    end_dt = _parse_iso(body.end_at).replace(tzinfo=None) if body.end_at else None
    if end_dt:
        end_dt = end_dt.astimezone(timezone.utc).replace(tzinfo=None)
    eid = await create_calendar_event(
        user_id,
        title=body.title,
        start_at=start_dt,
        description=body.description,
        end_at=end_dt,
    )
    # Index for semantic RAG (e.g. "when is my therapy?" -> finds this event)
    rag_text = f"Calendar event: {body.title} on {body.start_at}"
    if body.description:
        rag_text += f" — {body.description[:200]}"
    await add_memory(user_id, rag_text)
    return {"id": eid, "title": body.title, "start_at": body.start_at}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="message is required")
    user_id = DEFAULT_USER_ID
    session_id = None

    _max_log = 300
    _req_preview = req.message.strip()[: _max_log] + ("..." if len(req.message) > _max_log else "")
    log.info("Chat request | user_id=%s | message_len=%d", user_id, len(req.message))
    log.info("Request: %s", _req_preview)

    # Persist user message
    await add_turn(user_id, "user", req.message, session_id)
    log.info("Step: user message persisted to DB")

    # Run agent
    initial: AgentState = {
        "user_id": user_id,
        "session_id": session_id,
        "message": req.message,
    }
    try:
        log.info("Step: running agent (router -> psych path or general path)")
        result = await agent.ainvoke(initial)
    except Exception as e:
        import traceback
        log.exception("Agent failed: %s", e)
        msg = str(e) or "Unknown error"
        raise HTTPException(status_code=502, detail=f"Agent error: {msg}")

    response_text = result.get("response") or ""
    log.info("Step: agent done | emotion=%s | response_len=%d", result.get("emotion", ""), len(response_text))
    _res_preview = response_text[: _max_log] + ("..." if len(response_text) > _max_log else "")
    log.info("Response: %s", _res_preview)

    await add_turn(user_id, "assistant", response_text, session_id)
    log.info("Step: assistant message persisted to DB")

    # Long-term semantic memory (vector)
    try:
        emotion = result.get("emotion") or ""
        memory_text = f"User (emotion: {emotion}): {req.message[:300]}. Assistant: {response_text[:300]}"
        await add_memory(user_id, memory_text, emotion=emotion)
        log.info("Step: turn stored in long-term (vector) memory")
    except Exception as e:
        log.debug("Vector memory store skipped: %s", e)

    # Episodic memory: extract and store facts (e.g. "User's name is Balaji")
    try:
        facts = extract_episodic_facts(req.message)
        for fact in facts:
            await add_episodic_fact(user_id, fact)
        if facts:
            log.info("Step: stored %d episodic fact(s): %s", len(facts), facts[:3])
    except Exception as e:
        log.warning("Episodic store failed: %s", e)

    # Running summary: fold new turns into summary every SUMMARY_STEP turns (moving window + summarization)
    try:
        await maybe_update_summary(user_id, session_id)
    except Exception as e:
        log.debug("Summary update skipped: %s", e)

    log.info("Chat response sent")
    return ChatResponse(response=response_text)


@app.post("/chat/stream")
async def chat_stream_endpoint(req: ChatRequest):
    """Stream assistant reply as SSE. Same logic as /chat but final LLM call is streamed."""
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="message is required")
    user_id = DEFAULT_USER_ID
    session_id = None
    message = req.message.strip()

    _max_log = 500  # used in stream_with_persist for response log
    log.info("Chat stream request | user_id=%s | message_len=%d", user_id, len(message))
    log.info("Request: %s", message[: _max_log] + ("..." if len(message) > _max_log else ""))
    await add_turn(user_id, "user", req.message, session_id)

    initial: AgentState = {"user_id": user_id, "session_id": session_id, "message": message}
    try:
        router_out = run_router(initial)
    except Exception as e:
        log.exception("Stream: router failed: %s", e)
        raise HTTPException(status_code=502, detail=str(e))

    route = (router_out.get("route") or "general").strip().lower()
    query_type = (router_out.get("query_type") or "other").strip().lower()
    state = {**initial, **router_out}

    if route == "general":
        if query_type == "compute":
            # Run Python (calculator, date, expression) and get natural-language response
            messages = None  # stream path will use compute_response instead
        elif query_type == "calendar":
            # Create calendar event from message; stream path will use precomputed response
            messages = None
        elif query_type == "slack":
            # Send message to Slack; stream path will use precomputed response
            messages = None
        else:
            # Use full memory (summary + episodic + short-term + working) so "list what I asked" sees full history
            mem = await get_all_memory(user_id, session_id, message, use_vector=True)
            context = mem["combined"]
            system = FACTUAL_SYSTEM_PROMPT if query_type == "factual" else GENERAL_SYSTEM_PROMPT
            user_content = f"{context}\n\nCurrent user message: {message}" if context else message
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user_content}]
    else:
        state = {**initial, **router_out}
        state.update(await run_orchestrator(state))
        emotion_out = analyze_emotion(state)
        state["emotion"] = emotion_out.get("emotion", "")
        state["possible_cause"] = emotion_out.get("possible_cause", "")
        state.update(await retrieve_memory(state))
        emotion = state.get("emotion", "")
        possible_cause = state.get("possible_cause", "")
        retrieved = state.get("retrieved_memory", "")
        user_content = f"""Emotion detected: {emotion}. Possible cause: {possible_cause}.

Relevant context:
{retrieved}

User says: {message}

Provide supportive psychological guidance. You may write a few sentences or a short paragraph as needed. End with one reflective question when it fits."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}]

    stream_emotion = (state.get("emotion", "") if route == "psych" else "")

    # Compute path: run Python and get response (sync LLM + exec in executor)
    # Calendar path: create event from message (async)
    compute_response: str | None = None
    if route == "general" and query_type == "compute":
        loop = asyncio.get_event_loop()
        compute_response = await loop.run_in_executor(_stream_executor, lambda: run_compute_and_respond(message))
    elif route == "general" and query_type == "calendar":
        compute_response = await create_calendar_from_message(message, user_id)
    elif route == "general" and query_type == "slack":
        loop = asyncio.get_event_loop()
        compute_response = await loop.run_in_executor(_stream_executor, lambda: send_slack_from_message(message))

    async def stream_with_persist():
        full = []
        if compute_response is not None:
            # Yield compute result as a single SSE content chunk (no real streaming for compute)
            yield _sse_line({"content": compute_response})
            full.append(compute_response)
        else:
            async for sse in _stream_chat_response(messages):
                if sse.startswith("data: "):
                    try:
                        data = json.loads(sse[6:].strip())
                        if "content" in data:
                            full.append(data["content"])
                    except (json.JSONDecodeError, TypeError):
                        pass
                yield sse
        response_text = "".join(full).strip()
        _res_preview = response_text[: _max_log] + ("..." if len(response_text) > _max_log else "")
        log.info("Response: %s", _res_preview)

        async def _persist():
            await add_turn(user_id, "assistant", response_text, session_id)
            memory_text = f"User (emotion: {stream_emotion}): {message[:300]}. Assistant: {response_text[:300]}"
            await add_memory(user_id, memory_text, emotion=stream_emotion)
            for fact in extract_episodic_facts(message):
                await add_episodic_fact(user_id, fact)
            await maybe_update_summary(user_id, session_id)

        try:
            await asyncio.wait_for(asyncio.shield(_persist()), timeout=30.0)
        except asyncio.CancelledError:
            log.debug("Stream: persist cancelled (client disconnected)")
        except Exception as e:
            log.warning("Stream: persist after stream failed: %s", e)


    return StreamingResponse(
        stream_with_persist(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
