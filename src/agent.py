import asyncio
import json
import os
import re
import statistics
import time
from uuid import UUID, uuid4

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from jsonschema import ValidationError, validate
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask

from src.db import (
    CONFIG,
    ROOT,
    VERSION,
    connect,
    current_user,
    database_health,
    lifespan,
    redact,
    save_request,
)
from src.domain import Ticket
from src.model import answer, call, event, payload, plan
from src.retrieval import memories, remember, search

app = FastAPI(title="NimbusDesk agent", lifespan=lifespan)
SYSTEM = (ROOT / CONFIG["prompts"]["system"]).read_text()
SCHEMAS = json.loads((ROOT / "src/tools.json").read_text())
TOOLS = [{"type": "function", "function": {"name": name, "description": spec["description"], "parameters": spec["parameters"]}}
         for name, spec in SCHEMAS.items()]
SLOTS = asyncio.Semaphore(CONFIG["runtime"]["max_concurrency"])


def headers(user):
    return {"Authorization": "Bearer " + json.loads(os.environ["USER_TOKENS"])[user["user_id"]]}


def acquire(key):
    db = connect(autocommit=True)
    if not db.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS locked", (key,)).fetchone()["locked"]:
        db.close()
        raise HTTPException(409, "Another request is running")
    return db


def new_request(user, dialog, kind, content):
    request_id = str(uuid4())
    trace = {"request_id": request_id, "kind": kind, "user_id": user["user_id"], "dialog_id": dialog,
             "version": VERSION, "config": CONFIG, "input": content, "events": [], "text": "", "_started": time.perf_counter(),
             "ttft_seconds": None, "total_seconds": None}
    with connect() as db:
        db.execute("INSERT INTO agent_requests (request_id, user_id, dialog_id, state, trace) VALUES (%s, %s, %s, 'running', %s)",
                   (request_id, user["user_id"], dialog, Jsonb(redact(trace))))
    return request_id, trace


def get_history(user, dialog):
    with connect() as db:
        row = db.execute("SELECT messages FROM agent_dialogs WHERE user_id = %s AND dialog_id = %s", (user["user_id"], dialog)).fetchone()
    return row["messages"] if row else []


def context(history, question, docs, facts, trace):
    history, docs, facts = history.copy(), docs.copy(), facts.copy()
    while True:
        content = json.dumps({"question": question, "documents": docs, "preferences": facts}, ensure_ascii=False)
        messages = [{"role": "system", "content": SYSTEM}, *history, {"role": "user", "content": content}]
        try:
            payload(messages, TOOLS)
            event(trace, "context", time.perf_counter(), documents=docs, memory=facts, history_messages=len(history))
            return messages, docs
        except RuntimeError:
            if history:
                del history[:2]
            elif facts:
                facts.pop()
            elif docs:
                docs.pop()
            else:
                raise


async def execute(client, name, arguments, user, dialog, trace, question):
    started = time.perf_counter()
    try:
        if name not in SCHEMAS:
            raise ValueError("Unknown tool")
        validate(arguments, SCHEMAS[name]["parameters"])
        if name == "search_knowledge":
            result = await search(client, arguments["query"], trace)
        elif name == "create_ticket":
            body = Ticket(**arguments).model_dump()
            proposal_id = str(uuid4())
            with connect() as db:
                db.execute("UPDATE ticket_proposals SET active = false WHERE user_id = %s AND dialog_id = %s", (user["user_id"], dialog))
                db.execute("INSERT INTO ticket_proposals (proposal_id, user_id, dialog_id, body) VALUES (%s, %s, %s, %s)",
                           (proposal_id, user["user_id"], dialog, Jsonb(body)))
            result = {"proposal_id": proposal_id, "body": body, "confirmation_required": True}
        else:
            paths = {"get_account": "/account", "get_service_status": "/services/" + arguments.get("service_id", ""),
                     "get_ticket": "/tickets/" + arguments.get("ticket_id", "")}
            result = await call(client, "GET", os.environ["DOMAIN_URL"] + paths[name], trace, headers=headers(user), timeout=10)
        if name == "get_account":
            result["documents"] = (await search(client, question, trace))["documents"]
        validate(result, SCHEMAS[name]["result"])
    except (ValidationError, ValueError, httpx.HTTPError) as error:
        code = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
        result = {"error": {"type": type(error).__name__, "status": code, "message": "Tool call rejected or dependency unavailable"}}
        if isinstance(error, httpx.HTTPError) and (code is None or code == 429 or code >= 500):
            event(trace, "tool", started, name=name, arguments=arguments, result=result)
            raise
    event(trace, "tool", started, name=name, arguments=arguments, result=result)
    return result


def sse(name, data):
    return "event: " + name + "\ndata: " + json.dumps(data, ensure_ascii=False) + "\n\n"


async def reply(client, messages, trace, proposal):
    if proposal:
        body = proposal["body"]
        yield (f"Подготовлено предложение {proposal['proposal_id']}.\nТема: {body['subject']}\n"
               f"Описание: {body['description']}\nСервис: {body['service_id']}, приоритет: {body['priority']}.\n"
               f"Для создания обращения выполните отдельную команду confirm {proposal['proposal_id']}. "
               "Сообщение «да» в чате не создаёт обращение.")
    else:
        async for part in answer(client, messages, trace):
            yield part


async def run_chat(user, dialog, question, request_id, trace, lock):
    started = trace.pop("_started")
    state = "failed"
    sources = {}
    try:
        yield sse("start", {"request_id": request_id})
        async with asyncio.timeout(CONFIG["runtime"]["timeout_seconds"]), SLOTS:
            async with httpx.AsyncClient() as client:
                facts = await memories(client, user["user_id"], question, trace)
                history = get_history(user, dialog)
                docs = (await search(client, question, trace))["documents"] if re.search(r"\b[A-Z]{2,}-\d+\b", question) else []
                messages, docs = context(history, question, docs, facts, trace)
                sources.update({(d["document_id"], d["version"]): d for d in docs})
                repeats = {}
                count = 0
                proposal = None
                for step in range(CONFIG["runtime"]["max_steps"]):
                    message = await plan(client, messages, TOOLS, trace)
                    calls = message.get("tool_calls") or []
                    if not calls:
                        break
                    messages.append(message)
                    for tool in calls:
                        function = tool.get("function", {})
                        name, arguments = function.get("name", ""), function.get("arguments", {})
                        signature = json.dumps([name, arguments], sort_keys=True)
                        repeats[signature] = repeats.get(signature, 0) + 1
                        count += 1
                        if count > CONFIG["runtime"]["max_tool_calls"] or repeats[signature] > CONFIG["runtime"]["max_repeats"]:
                            raise RuntimeError("tool_limit")
                        result = await execute(client, name, arguments, user, dialog, trace, question)
                        messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result, ensure_ascii=False)})
                        if "documents" in result:
                            sources.update({(d["document_id"], d["version"]): d for d in result.get("documents", [])})
                        if "proposal_id" in result:
                            proposal = result
                            yield sse("proposal", result)
                    if proposal:
                        break
                else:
                    raise RuntimeError("step_limit")
                yield sse("sources", [{"document_id": k[0], "version": k[1]} for k in sources])
                async for part in reply(client, messages, trace, proposal):
                    if trace["ttft_seconds"] is None and part.strip():
                        trace["ttft_seconds"] = round(time.perf_counter() - started, 4)
                    trace["text"] += part
                    yield sse("text", {"text": part})
                if sources:
                    citations = "\n\nИсточники: " + ", ".join(f"[{k[0]}:v{k[1]}]" for k in sources)
                    trace["text"] += citations
                    yield sse("text", {"text": citations})
                with connect() as db:
                    updated = history + [{"role": "user", "content": question}, {"role": "assistant", "content": trace["text"]}]
                    db.execute("""INSERT INTO agent_dialogs VALUES (%s, %s, %s)
                        ON CONFLICT (user_id, dialog_id) DO UPDATE SET messages = EXCLUDED.messages""",
                               (user["user_id"], dialog, Jsonb(updated)))
                state = "completed"
    except asyncio.CancelledError:
        state = "cancelled"
        raise
    except TimeoutError:
        state = "timed_out"
        trace["error"] = "Request deadline exceeded"
    except RuntimeError as error:
        state = "limit"
        trace["error"] = str(error)
    except Exception as error:
        trace["error"] = type(error).__name__
    finally:
        trace["total_seconds"] = round(time.perf_counter() - started, 4)
        try:
            save_request(request_id, state, trace)
        finally:
            lock.close()
    yield sse("finish", {"request_id": request_id, "state": state, "error": trace.get("error")})


@app.get("/health")
async def health():
    result = database_health()
    async with httpx.AsyncClient(timeout=3) as client:
        response = await client.get(os.environ["DOMAIN_URL"] + "/health")
        response.raise_for_status()
        try:
            response = await client.get(os.environ["OLLAMA_URL"] + "/api/tags")
            response.raise_for_status()
            result["models"] = [m["name"] for m in response.json()["models"]]
        except httpx.HTTPError:
            result["models"] = []
    return {**result, "domain": "ok"}


class Chat(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=4000)


@app.post("/dialogs/{dialog}", response_class=StreamingResponse, responses={200: {
    "description": "SSE events: start(request_id), sources, proposal(proposal_id, body), text(text), finish(state). Only text contains answer fragments.",
    "content": {"text/event-stream": {}}}})
def chat(dialog: str, body: Chat, user: dict = Depends(current_user)):
    lock = acquire("chat:" + user["user_id"] + ":" + dialog)
    try:
        request_id, trace = new_request(user, dialog, "chat", body.content)
    except BaseException:
        lock.close()
        raise
    return StreamingResponse(run_chat(user, dialog, body.content, request_id, trace, lock),
                             media_type="text/event-stream", headers={"X-Request-ID": request_id, "Cache-Control": "no-cache"},
                             background=BackgroundTask(lock.close))


@app.get("/dialogs/{dialog}")
def history(dialog: str, user: dict = Depends(current_user)):
    return get_history(user, dialog)


@app.get("/requests/{request_id}")
def get_request(request_id: UUID, user: dict = Depends(current_user)):
    with connect() as db:
        row = db.execute("SELECT state, trace FROM agent_requests WHERE request_id = %s AND user_id = %s", (request_id, user["user_id"])).fetchone()
    if row is None:
        raise HTTPException(404, "Request not found")
    return row


@app.get("/metrics")
def metrics(user: dict = Depends(current_user)):
    with connect() as db:
        rows = db.execute("SELECT state, trace FROM agent_requests WHERE user_id = %s AND state <> 'running'", (user["user_id"],)).fetchall()
    first = [r["trace"]["ttft_seconds"] for r in rows if r["trace"]["ttft_seconds"] is not None]
    total = [r["trace"]["total_seconds"] for r in rows]
    return {"requests": len(rows), "errors": sum(r["state"] in ("failed", "timed_out", "limit") for r in rows),
            "error_rate": sum(r["state"] in ("failed", "timed_out", "limit") for r in rows) / len(rows) if rows else 0,
            "cancelled": sum(r["state"] == "cancelled" for r in rows),
            "median_ttft_seconds": statistics.median(first) if first else None,
            "median_total_seconds": statistics.median(total) if total else None}


@app.get("/memory")
def list_memory(user: dict = Depends(current_user)):
    with connect() as db:
        return db.execute("SELECT key, value, version FROM memory_facts WHERE user_id = %s AND NOT deleted ORDER BY key", (user["user_id"],)).fetchall()


@app.get("/memory/search")
async def search_memory(query: str, user: dict = Depends(current_user)):
    async with httpx.AsyncClient() as client:
        return await memories(client, user["user_id"], query)


@app.put("/memory/{key}")
async def put_memory(key: str, body: Chat, user: dict = Depends(current_user)):
    if not 1 <= len(key) <= 100:
        raise HTTPException(422, "Invalid memory key")
    async with httpx.AsyncClient() as client:
        return await remember(client, user["user_id"], key, body.content)


@app.delete("/memory/{key}")
def delete_memory(key: str, user: dict = Depends(current_user)):
    with connect() as db:
        db.execute("UPDATE memory_facts SET deleted = true, version = version + 1 WHERE user_id = %s AND key = %s", (user["user_id"], key))
    return {"deleted": True}


@app.post("/proposals/{proposal_id}/confirm")
async def confirm(proposal_id: UUID, user: dict = Depends(current_user), x_fault: str = Header(default="")):
    lock = acquire("confirm:" + str(proposal_id))
    try:
        with connect() as db:
            row = db.execute("SELECT * FROM ticket_proposals WHERE proposal_id = %s AND user_id = %s FOR UPDATE", (proposal_id, user["user_id"])).fetchone()
            if row is None:
                raise HTTPException(404, "Proposal not found")
            if not row["active"]:
                raise HTTPException(409, "Proposal was replaced")
            db.execute("UPDATE ticket_proposals SET confirmed = true WHERE proposal_id = %s", (proposal_id,))
        request_id, trace = new_request(user, row["dialog_id"], "confirm", str(proposal_id))
        started = trace.pop("_started")
        state = "failed"
        result = None
        try:
            async with asyncio.timeout(CONFIG["runtime"]["timeout_seconds"]), SLOTS:
                async with httpx.AsyncClient() as client:
                    outgoing = {**headers(user), "X-Service-Key": os.environ["SERVICE_KEY"], "Idempotency-Key": str(proposal_id)}
                    if os.environ.get("TEST_MODE") == "1":
                        outgoing["X-Fault"] = x_fault
                    event(trace, "confirmation", started, proposal_id=str(proposal_id), body=row["body"])
                    result = await call(client, "POST", os.environ["DOMAIN_URL"] + "/tickets", trace,
                                        headers=outgoing, json=row["body"], timeout=10)
                    event(trace, "tool", started, name="create_ticket", arguments=row["body"], result=result)
                    state = "completed"
        except asyncio.CancelledError:
            state = "cancelled"
            raise
        except TimeoutError:
            state = "timed_out"
        except Exception as error:
            trace["error"] = type(error).__name__
        finally:
            trace["total_seconds"] = round(time.perf_counter() - started, 4)
            save_request(request_id, state, trace)
        if result is None:
            raise HTTPException(502, {"request_id": request_id, "state": state})
        return {"request_id": request_id, **result}
    finally:
        lock.close()
